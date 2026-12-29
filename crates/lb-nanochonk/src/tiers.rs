//! Where each routed expert lives: on a card, in RAM, or in the weight file on disk (the operator's order of 2026-12-29: "hot
//! experts in vram then ram optane ssd"). This file only decides; `dev.rs` moves the bytes.
//!
//! "Hot" is counted: how often the router picked an expert, in the form `lb-pack` writes and reads (`layer expert count` a
//! line, see docs/PACKING.md). All routed experts of this family have one size, so the most picked ones go first: onto the
//! cards in the order the cards are given until each card's budget is full, then into RAM until its budget is full; the rest
//! stays in the file and is read when the router asks for it.

use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// slot `slot` of this layer's bank on card `card`
    Card { card: usize, slot: usize },
    /// a copy of its own in host memory
    Ram,
    /// read from the weight file each time (the Optane copy, or the SSD copy when there is none)
    Disk,
}

/// How often each expert was picked: `(layer, expert) -> count`.
pub type Counts = HashMap<(usize, usize), u64>;

/// Read counts in the `layer expert count` form. Lines that start with `#` and empty lines are skipped; anything else that
/// does not parse is an error, with its line number.
pub fn parse_counts(text: &str) -> Result<Counts, String> {
    let mut out = Counts::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        let num = |i: usize| f.get(i).and_then(|s| s.parse::<u64>().ok()).ok_or_else(|| format!("line {}: {line:?} is not `layer expert count`", n + 1));
        if f.len() != 3 {
            return Err(format!("line {}: {line:?} is not `layer expert count`", n + 1));
        }
        *out.entry((num(0)? as usize, num(1)? as usize)).or_insert(0) += num(2)?;
    }
    Ok(out)
}

/// The same form back, most picked first (ties: lower layer, lower expert).
pub fn format_counts(counts: &Counts) -> String {
    let mut v: Vec<(&(usize, usize), &u64)> = counts.iter().filter(|c| *c.1 > 0).collect();
    v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    v.iter().map(|((l, e), c)| format!("{l} {e} {c}\n")).collect()
}

/// The plan: for each expert layer (in `layers`), the place of each of its `n_expert` experts.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub place: HashMap<usize, Vec<Place>>,
    /// experts on each card, in RAM, on disk
    pub on_card: Vec<usize>,
    pub in_ram: usize,
    pub on_disk: usize,
}

/// Lay the experts of `layers` out. `expert_bytes`: one expert on a card or in RAM. `card_bytes[i]`: what card `i` may spend
/// on experts; `ram_bytes`: what host memory may hold. An expert that was never counted ranks after every counted one, in
/// layer and expert order, so the plan is the same each time.
pub fn plan(layers: &[usize], n_expert: usize, expert_bytes: usize, card_bytes: &[usize], ram_bytes: usize, counts: &Counts) -> Plan {
    plan_at(layers, n_expert, expert_bytes, card_bytes, ram_bytes, counts, &HashMap::new())
}

/// [`plan`] where a layer's experts may only go on the card that holds the layer (`home`: layer -> card), so that the layer runs
/// on that card without a trip to another: an expert that finds its card full goes to RAM or stays in the file even when
/// another card has room. A layer without a home takes any card, in order.
pub fn plan_at(layers: &[usize], n_expert: usize, expert_bytes: usize, card_bytes: &[usize], ram_bytes: usize, counts: &Counts, home: &HashMap<usize, usize>) -> Plan {
    let mut all: Vec<(u64, usize, usize)> = layers.iter().flat_map(|&l| (0..n_expert).map(move |e| (l, e))).map(|(l, e)| (counts.get(&(l, e)).copied().unwrap_or(0), l, e)).collect();
    all.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut place: HashMap<usize, Vec<Place>> = layers.iter().map(|&l| (l, vec![Place::Disk; n_expert])).collect();
    let mut room: Vec<usize> = card_bytes.iter().map(|b| b / expert_bytes.max(1)).collect();
    let mut ram_room = ram_bytes / expert_bytes.max(1);
    // next free slot of each (layer, card)
    let mut slots: HashMap<(usize, usize), usize> = HashMap::new();
    let (mut on_card, mut in_ram, mut on_disk) = (vec![0usize; card_bytes.len()], 0usize, 0usize);
    for (_, l, e) in all {
        let card = match home.get(&l) {
            Some(&c) => (room[c] > 0).then_some(c),
            None => room.iter().position(|r| *r > 0),
        };
        let p = if let Some(card) = card {
            room[card] -= 1;
            on_card[card] += 1;
            let s = slots.entry((l, card)).or_insert(0);
            *s += 1;
            Place::Card { card, slot: *s - 1 }
        } else if ram_room > 0 {
            ram_room -= 1;
            in_ram += 1;
            Place::Ram
        } else {
            on_disk += 1;
            Place::Disk
        };
        place.get_mut(&l).unwrap()[e] = p;
    }
    Plan { place, on_card, in_ram, on_disk }
}

/// The experts of `layer` that the plan puts on `card`, by slot.
pub fn bank(plan: &Plan, layer: usize, card: usize) -> Vec<usize> {
    let mut v: Vec<(usize, usize)> = plan.place[&layer].iter().enumerate().filter_map(|(e, p)| match p { Place::Card { card: c, slot } if *c == card => Some((*slot, e)), _ => None }).collect();
    v.sort_unstable();
    v.into_iter().map(|x| x.1).collect()
}

/// What a run looked up, by tier.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Served {
    pub card: u64,
    pub ram: u64,
    pub disk: u64,
    /// bytes read from the weight file for the disk tier, and the seconds those reads took
    pub disk_bytes: u64,
    pub disk_s: f64,
    /// computed by another machine out of its RAM (`far`)
    pub far: u64,
    /// asked there without an answer in time: these were computed from the file and count there
    pub far_missed: u64,
}

impl Served {
    pub fn total(&self) -> u64 {
        self.card + self.ram + self.far + self.disk
    }
    pub fn add(&mut self, o: &Served) {
        self.card += o.card;
        self.ram += o.ram;
        self.disk += o.disk;
        self.disk_bytes += o.disk_bytes;
        self.disk_s += o.disk_s;
        self.far += o.far;
        self.far_missed += o.far_missed;
    }
    /// "card 812 (81.2 %), RAM 150 (15.0 %), file 38 (3.8 %)"; with a far machine its share stands before the file's
    pub fn line(&self) -> String {
        let t = self.total().max(1) as f64;
        let pct = |n: u64| 100.0 * n as f64 / t;
        let far = if self.far + self.far_missed > 0 { format!(", far RAM {} ({:.1} %, {} more came too late)", self.far, pct(self.far), self.far_missed) } else { String::new() };
        format!("card {} ({:.1} %), RAM {} ({:.1} %){far}, file {} ({:.1} %)", self.card, pct(self.card), self.ram, pct(self.ram), self.disk, pct(self.disk))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(v: &[(usize, usize, u64)]) -> Counts {
        v.iter().map(|&(l, e, c)| ((l, e), c)).collect()
    }

    #[test]
    fn counts_are_read_and_written_in_the_lb_pack_form() {
        let c = parse_counts("# from a warm-up\n3 7 12\n\n3 8 1\n4 0 40\n3 7 3\n").unwrap();
        assert_eq!(c, counts(&[(3, 7, 15), (3, 8, 1), (4, 0, 40)]));
        assert_eq!(format_counts(&c), "4 0 40\n3 7 15\n3 8 1\n");
        assert!(parse_counts("3 7\n").unwrap_err().contains("line 1"));
        assert!(parse_counts("3 7 x\n").is_err());
    }

    #[test]
    fn the_most_picked_go_on_the_cards_then_ram_then_the_file() {
        // two layers of 4 experts, one expert is 10 bytes; card 0 holds 2, card 1 holds 1, RAM holds 2
        let c = counts(&[(5, 0, 9), (5, 1, 50), (5, 2, 7), (6, 3, 30), (6, 0, 8), (6, 1, 2)]);
        let p = plan(&[5, 6], 4, 10, &[25, 10], 20, &c);
        assert_eq!(p.place[&5][1], Place::Card { card: 0, slot: 0 }, "50 picks: the first card");
        assert_eq!(p.place[&6][3], Place::Card { card: 0, slot: 0 }, "30 picks: the first card, slot 0 of ITS layer's bank");
        assert_eq!(p.place[&5][0], Place::Card { card: 1, slot: 0 }, "9 picks: the second card");
        assert_eq!((p.place[&6][0], p.place[&5][2]), (Place::Ram, Place::Ram), "8 and 7 picks: RAM");
        assert_eq!(p.place[&6][1], Place::Disk, "2 picks: the file");
        assert_eq!((p.place[&5][3], p.place[&6][2]), (Place::Disk, Place::Disk), "never picked: the file");
        assert_eq!((p.on_card.clone(), p.in_ram, p.on_disk), (vec![2, 1], 2, 3));
        assert_eq!(bank(&p, 5, 0), vec![1]);
        assert_eq!(bank(&p, 6, 1), Vec::<usize>::new());
    }

    #[test]
    fn with_room_for_all_everything_is_on_a_card_and_slots_count_up_within_a_layer() {
        let p = plan(&[2], 3, 10, &[100], 0, &Counts::new());
        assert_eq!(p.place[&2], vec![Place::Card { card: 0, slot: 0 }, Place::Card { card: 0, slot: 1 }, Place::Card { card: 0, slot: 2 }]);
        assert_eq!(bank(&p, 2, 0), vec![0, 1, 2]);
        // no card and no RAM: all from the file
        let p = plan(&[2], 3, 10, &[], 0, &Counts::new());
        assert_eq!((p.on_disk, p.in_ram), (3, 0));
    }

    #[test]
    fn the_counters_say_which_share_each_tier_served() {
        let s = Served { card: 812, ram: 150, disk: 38, ..Served::default() };
        assert_eq!(s.total(), 1000);
        assert_eq!(s.line(), "card 812 (81.2 %), RAM 150 (15.0 %), file 38 (3.8 %)");
        let mut t = Served { far: 1000, far_missed: 2, ..Served::default() };
        t.add(&s);
        assert_eq!(t.line(), "card 812 (40.6 %), RAM 150 (7.5 %), far RAM 1000 (50.0 %, 2 more came too late), file 38 (1.9 %)");
    }

    #[test]
    fn a_layer_with_a_home_card_never_spills_onto_another_card() {
        // two layers of 4 experts of 10 bytes; card 0 has room for 2, card 1 for 8; layer 0 lives on card 0, layer 1 on card 1
        let home: HashMap<usize, usize> = [(0, 0), (1, 1)].into_iter().collect();
        let counts: Counts = [((0, 0), 9), ((0, 1), 8), ((0, 2), 7), ((1, 3), 1)].into_iter().collect();
        let p = plan_at(&[0, 1], 4, 10, &[20, 80], 10, &counts, &home);
        assert_eq!(p.place[&0][0], Place::Card { card: 0, slot: 0 });
        assert_eq!(p.place[&0][1], Place::Card { card: 0, slot: 1 });
        // the third of layer 0 finds card 0 full: RAM, although card 1 has room
        assert_eq!(p.place[&0][2], Place::Ram);
        assert_eq!(p.place[&0][3], Place::Disk);
        assert!(p.place[&1].iter().all(|x| matches!(x, Place::Card { card: 1, .. })));
        assert_eq!((p.on_card.clone(), p.in_ram, p.on_disk), (vec![2, 4], 1, 1));
    }
}
