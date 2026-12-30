//! The tier behind this machine's RAM: another machine that holds experts in ITS memory and computes them there, each
//! expert's rows on the socket whose memory they lie in (`lb-expert-host --backend near`). A picked expert that is neither
//! on a card nor in RAM is asked from it: 768 numbers go out, 768 come back; the weights stay where they are.
//!
//! The weight file on this machine's own disk stays the net below: an answer that is late, refused or broken leaves its
//! experts to the file, the connection is dropped (a late answer would be taken for the next one's) and made again on a
//! thread of its own, after a pause that doubles while it keeps failing. A token is never lost to the far machine, it only
//! waits up to the deadline once. The sums are made by the caller in the order the router picked, so it makes no
//! difference to them which answer came first.

use crate::client::HostClient;
use crate::placement::Wait;
use crate::wire::RunReply;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

type R<T> = Result<T, String>;

/// Requests on their way at once. The RDMA transport posts 8 receive buffers: more answers than that and the sender stalls.
const UNDER_WAY: usize = 6;
const PAUSE_MIN: Duration = Duration::from_secs(5);
const PAUSE_MAX: Duration = Duration::from_secs(300);
/// Bounds the connect and the hello.
const HELLO: Duration = Duration::from_secs(3);

/// The knobs of the far tier.
#[derive(Clone, Debug, PartialEq)]
pub struct FarKnobs {
    /// `rdma://10.0.0.1:7412`, `tcp://...`, `unix://...`
    pub addr: String,
    /// How long a step waits for the far machine's answers, counted from its first request.
    pub deadline: Duration,
    pub wait: Wait,
}

impl FarKnobs {
    pub fn new(addr: &str) -> Self {
        FarKnobs { addr: addr.to_string(), deadline: Duration::from_millis(50), wait: Wait::Spin(500) }
    }
}

struct Link {
    client: Option<HostClient>,
    /// a thread is making the connection again
    trying: bool,
    /// not before this moment
    again_at: Instant,
    pause: Duration,
    /// why it is down, said once
    why: String,
}

pub struct Far {
    k: FarKnobs,
    /// identity of the model file: a host with another file is never asked
    fingerprint: [u8; 16],
    d: usize,
    link: Arc<Mutex<Link>>,
}

/// How long one request took ([`Sent::collect`]), in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Took {
    /// handing the request over: the caller can do nothing else in this time
    pub send: f64,
    /// from the request to the answer in hand
    pub all: f64,
    /// the answer was not there yet when the caller came for it: then `all` is what the far machine took, else only a limit to it
    pub waited: bool,
}

/// One request: experts of one layer for one token.
pub struct Ask<'a> {
    pub layer: u16,
    pub ids: Vec<u16>,
    pub x: &'a [f32],
}

fn hello(k: &FarKnobs, fingerprint: &[u8; 16], d: usize) -> R<HostClient> {
    let c = HostClient::connect(&k.addr, k.wait, HELLO).map_err(|e| format!("{}: {e}", k.addr))?;
    if c.info.fingerprint != *fingerprint {
        return Err(format!("{}: it holds another model file", k.addr));
    }
    if c.info.d as usize != d {
        return Err(format!("{}: its experts are {} wide, ours {d}", k.addr, c.info.d));
    }
    Ok(c)
}

impl Far {
    /// Connects at once; a machine that does not answer now is asked again later, so this never fails for that.
    pub fn new(k: FarKnobs, fingerprint: [u8; 16], d: usize) -> Self {
        let mut l = Link { client: None, trying: false, again_at: Instant::now(), pause: PAUSE_MIN, why: String::new() };
        match hello(&k, &fingerprint, d) {
            Ok(c) => l.client = Some(c),
            Err(e) => down(&mut l, e),
        }
        Far { k, fingerprint, d, link: Arc::new(Mutex::new(l)) }
    }

    /// "rdma, 14336 experts, near" or why it is not there.
    pub fn line(&self) -> String {
        let l = self.link.lock().unwrap();
        match &l.client {
            Some(c) => format!("{} ({}), {} experts, {} backend", self.k.addr, c.transport(), c.info.n_held(), c.info.backend),
            None => format!("not there now ({}); asked again later", l.why),
        }
    }

    /// The far machine for one step, or nothing while it is away (then this starts the next try when its time has come).
    pub fn turn(&self) -> Option<Turn<'_>> {
        let mut l = self.link.lock().unwrap();
        if l.client.is_none() {
            if !l.trying && Instant::now() >= l.again_at {
                l.trying = true;
                let (link, k, f, d) = (self.link.clone(), self.k.clone(), self.fingerprint, self.d);
                std::thread::spawn(move || {
                    let r = hello(&k, &f, d);
                    let mut l = link.lock().unwrap();
                    l.trying = false;
                    match r {
                        Ok(c) => {
                            eprintln!("far tier: {} is back", k.addr);
                            l.client = Some(c);
                        }
                        Err(e) => down(&mut l, e),
                    }
                });
            }
            return None;
        }
        Some(Turn { l, deadline: self.k.deadline })
    }
}

fn down(l: &mut Link, why: String) {
    if l.why != why {
        eprintln!("far tier: {why}; its experts come from the weight file, next try in {} s", l.pause.as_secs());
    }
    l.client = None;
    l.why = why;
    l.again_at = Instant::now() + l.pause;
    l.pause = (l.pause * 2).min(PAUSE_MAX);
}

pub struct Turn<'a> {
    l: MutexGuard<'a, Link>,
    deadline: Duration,
}

impl<'a> Turn<'a> {
    /// Wait up to `d` for this request, when that is longer than the knob says: a batch of tokens takes longer than one.
    pub fn within(mut self, d: Duration) -> Self {
        self.deadline = self.deadline.max(d);
        self
    }

    pub fn holds(&self, layer: usize, expert: usize) -> bool {
        self.l.client.as_ref().is_some_and(|c| c.info.holds(layer, expert))
    }

    /// The experts of `layer` it holds, of `n`.
    pub fn held(&self, layer: usize, n: usize) -> Vec<u16> {
        (0..n).filter(|&e| self.holds(layer, e)).map(|e| e as u16).collect()
    }

    /// Send the requests, do `local` meanwhile, collect. For each request its experts' outputs one after the other, or
    /// nothing: then the caller computes them itself. (More than `UNDER_WAY` requests: the first answers are read before
    /// the last requests leave.)
    pub fn ask<T>(mut self, asks: &[Ask<'_>], local: impl FnOnce() -> T) -> (T, Vec<Option<Vec<f32>>>) {
        let until = Instant::now() + self.deadline;
        let mut got: Vec<Option<Vec<f32>>> = asks.iter().map(|_| None).collect();
        let mut fault: Option<String> = None;
        let mut read = 0;
        for (i, a) in asks.iter().enumerate() {
            if i - read == UNDER_WAY {
                match self.collect(asks[read].ids.len() * asks[read].x.len(), until) {
                    Ok(y) => got[read] = y,
                    Err(e) => fault = Some(e),
                }
                read += 1;
            }
            if fault.is_some() {
                break;
            }
            let groups = vec![&[0u32][..]; a.ids.len()];
            let c = self.l.client.as_mut().expect("a turn has a connection");
            if let Err(e) = c.send_run(a.layer, &a.ids, &groups, a.x, 1, a.x.len()) {
                fault = Some(e.to_string());
                break;
            }
        }
        let t = local();
        while fault.is_none() && read < asks.len() {
            match self.collect(asks[read].ids.len() * asks[read].x.len(), until) {
                Ok(y) => got[read] = y,
                Err(e) => fault = Some(e),
            }
            read += 1;
        }
        match fault {
            Some(e) => down(&mut self.l, e),
            None if !asks.is_empty() => {
                self.l.pause = PAUSE_MIN;
                self.l.why.clear();
            }
            None => {}
        }
        (t, got)
    }

    /// One request for one layer: it leaves now, and the caller does its own share until it comes for the answer. Nothing: it could not be sent.
    pub fn send(self, a: &Ask<'_>) -> Option<Sent<'a>> {
        let groups = vec![&[0u32][..]; a.ids.len()];
        self.send_rows(a.layer, &a.ids, &groups, a.x, 1)
    }

    /// [`Self::send`] for `m` tokens at once, whose inputs lie one after the other in `x`: `groups[i]` = the tokens expert `ids[i]` is for. The
    /// answer has an output for each of them, in that order. (An answer over 8 MB fills the receive buffers of an RDMA connection.)
    pub fn send_rows(mut self, layer: u16, ids: &[u16], groups: &[&[u32]], x: &[f32], m: usize) -> Option<Sent<'a>> {
        let (began, d) = (Instant::now(), x.len() / m);
        let c = self.l.client.as_mut().expect("a turn has a connection");
        if let Err(e) = c.send_run(layer, ids, groups, x, m, d) {
            down(&mut self.l, e.to_string());
            return None;
        }
        let want = d * groups.iter().map(|g| g.len()).sum::<usize>();
        Some(Sent { until: began + self.deadline, send: began.elapsed().as_secs_f64() * 1e3, began, want, turn: self })
    }

    /// The oldest answer: outputs, or nothing when the host refused (it gave an expert away: the connection stays good and
    /// its list is asked for again by the next connection). `Err`: the connection is no good any more.
    fn collect(&mut self, want: usize, until: Instant) -> R<Option<Vec<f32>>> {
        match self.l.client.as_mut().expect("a turn has a connection").recv_run(Some(until)) {
            Ok(RunReply::Ok { y, .. }) if y.len() == want => Ok(Some(y)),
            Ok(RunReply::Ok { y, .. }) => Err(format!("{} numbers, {want} were asked for", y.len())),
            Ok(RunReply::Refused { .. }) => Ok(None),
            Ok(RunReply::Error(e)) => Err(e),
            Err(e) => Err(e.to_string()),
        }
    }
}

/// A request that is on its way ([`Turn::send`]).
pub struct Sent<'a> {
    turn: Turn<'a>,
    began: Instant,
    until: Instant,
    send: f64,
    want: usize,
}

impl Sent<'_> {
    /// The experts' outputs one after the other, or nothing (late, refused, broken: the caller computes them itself), and how long it took.
    pub fn collect(mut self) -> (Option<Vec<f32>>, Took) {
        let came = Instant::now();
        let r = self.turn.collect(self.want, self.until);
        let (left, all) = (came.elapsed().as_secs_f64() * 1e3, self.began.elapsed().as_secs_f64() * 1e3);
        // an answer that was there already takes a moment to read, too
        let took = Took { send: self.send, all, waited: left > (0.1 * all).max(0.02) };
        let y = match r {
            Ok(y) => {
                self.turn.l.pause = PAUSE_MIN;
                self.turn.l.why.clear();
                y
            }
            Err(e) => {
                down(&mut self.turn.l, e);
                None
            }
        };
        (y, took)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::{self, Conn};
    use crate::wire::{self, HostInfo, Kind, Run};

    const D: usize = 4;
    const F: [u8; 16] = [7; 16];

    /// What the stand-in host does with its n-th `Run` (counted over all connections).
    #[derive(Clone, Copy, PartialEq)]
    enum Do {
        Answer,
        Late(u64),
        Refuse,
        Hang,
    }

    fn serve(c: &mut Box<dyn Conn>, f: [u8; 16], n: &mut usize, plan: &dyn Fn(usize) -> Do) -> std::io::Result<()> {
        let (mut buf, mut out, mut run) = (Vec::new(), Vec::new(), Run::default());
        loop {
            c.recv(&mut buf, None)?;
            let (kind, seq) = wire::peek(&buf).unwrap();
            if kind == Kind::Hello {
                // holds experts 0 to 99 of layers 0 and 1
                let held = vec![u64::MAX, (1 << 36) - 1, u64::MAX, (1 << 36) - 1];
                wire::encode_hello_ok(&mut out, seq, &HostInfo { fingerprint: f, d: D as u32, n_ff: 8, n_layer: 2, n_expert: 128, held_words: 2, held, arith: 0, backend: "test".into(), name: "t".into() });
                c.send(&out)?;
                continue;
            }
            wire::decode_run(&buf, &mut run).unwrap();
            let what = plan(*n);
            *n += 1;
            match what {
                Do::Hang => return Ok(()),
                Do::Refuse => wire::encode_refused(&mut out, seq, run.layer, &run.ids),
                _ => {
                    if let Do::Late(ms) = what {
                        std::thread::sleep(Duration::from_millis(ms));
                    }
                    wire::begin_run_ok(&mut out, seq, 0, run.ids.len() as u16, D as u32);
                    for &e in &run.ids {
                        wire::put_f32s(&mut out, &run.x.iter().map(|x| x * (1000 * run.layer as usize + e as usize) as f32).collect::<Vec<_>>());
                    }
                }
            }
            c.send(&out)?;
        }
    }

    fn host(f: [u8; 16], plan: impl Fn(usize) -> Do + Send + 'static) -> String {
        let mut l = transport::listen("tcp://127.0.0.1:0", Wait::Block).unwrap();
        let addr = l.local();
        std::thread::spawn(move || {
            let mut n = 0;
            while let Ok(mut c) = l.accept() {
                let _ = serve(&mut c, f, &mut n, &plan);
            }
        });
        addr
    }

    fn far(addr: &str, ms: u64) -> Far {
        Far::new(FarKnobs { deadline: Duration::from_millis(ms), ..FarKnobs::new(addr) }, F, D)
    }

    fn want(layer: usize, ids: &[u16], x: &[f32]) -> Vec<f32> {
        ids.iter().flat_map(|&e| x.iter().map(move |v| v * (1000 * layer + e as usize) as f32)).collect()
    }

    #[test]
    fn every_token_gets_its_own_experts_back_also_when_there_are_more_requests_than_buffers() {
        let f = far(&host(F, |_| Do::Answer), 2000);
        let xs: Vec<Vec<f32>> = (0..20).map(|i| (0..D).map(|j| (i * 10 + j) as f32).collect()).collect();
        let asks: Vec<Ask> = xs.iter().enumerate().map(|(i, x)| Ask { layer: (i % 2) as u16, ids: vec![i as u16, 99 - i as u16], x }).collect();
        let t = f.turn().unwrap();
        assert!(t.holds(1, 99) && !t.holds(1, 100) && !t.holds(2, 0));
        let (l, got) = t.ask(&asks, || 42);
        assert_eq!(l, 42);
        for (a, y) in asks.iter().zip(&got) {
            assert_eq!(y.as_ref().unwrap(), &want(a.layer as usize, &a.ids, a.x));
        }
    }

    #[test]
    fn a_late_answer_is_left_out_and_never_taken_for_the_next_one() {
        // the second request is late; the first is used, the rest are left to the caller
        let f = far(&host(F, |n| if n == 1 { Do::Late(400) } else { Do::Answer }), 100);
        let x = [1f32, 2.0, 3.0, 4.0];
        let asks: Vec<Ask> = (0..3).map(|i| Ask { layer: 0, ids: vec![i], x: &x }).collect();
        let t0 = Instant::now();
        let ((), got) = f.turn().unwrap().ask(&asks, || ());
        assert!(t0.elapsed() < Duration::from_millis(300), "waited {:?}", t0.elapsed());
        assert_eq!(got[0].as_ref().unwrap(), &want(0, &[0], &x));
        assert!(got[1].is_none() && got[2].is_none());
        // away for now, then back on a connection of its own: the late answer is gone with the old one
        assert!(f.turn().is_none());
        f.link.lock().unwrap().again_at = Instant::now();
        let end = Instant::now() + Duration::from_secs(5);
        let t = loop {
            if let Some(t) = f.turn() {
                break t;
            }
            assert!(Instant::now() < end, "it never came back");
            std::thread::sleep(Duration::from_millis(10));
        };
        let ((), got) = t.ask(&[Ask { layer: 1, ids: vec![9], x: &x }], || ());
        assert_eq!(got[0].as_ref().unwrap(), &want(1, &[9], &x));
        assert_eq!(f.link.lock().unwrap().pause, PAUSE_MIN);
    }

    #[test]
    fn a_refusal_leaves_the_connection_good_and_a_hang_up_does_not() {
        let f = far(&host(F, |n| match n { 0 => Do::Refuse, 2 => Do::Hang, _ => Do::Answer }), 1000);
        let x = [1f32; D];
        let asks: Vec<Ask> = (0..2).map(|i| Ask { layer: 0, ids: vec![i + 3], x: &x }).collect();
        let ((), got) = f.turn().unwrap().ask(&asks, || ());
        assert!(got[0].is_none());
        assert_eq!(got[1].as_ref().unwrap(), &want(0, &[4], &x));
        let ((), got) = f.turn().unwrap().ask(&asks, || ());
        assert!(got.iter().all(|g| g.is_none()));
        assert!(f.turn().is_none());
        assert!(f.line().contains("not there now"));
    }

    #[test]
    fn a_host_with_another_file_or_no_host_is_not_asked() {
        let f = far(&host([8; 16], |_| Do::Answer), 1000);
        assert!(f.turn().is_none());
        assert!(f.line().contains("another model file"), "{}", f.line());
        let f = far("tcp://127.0.0.1:1", 1000);
        assert!(f.turn().is_none());
    }

    #[test]
    fn a_request_is_sent_and_collected_and_says_how_long_it_took() {
        let f = far(&host(F, |n| match n { 1 => Do::Late(30), 2 => Do::Late(400), _ => Do::Answer }), 150);
        let x = [1f32, 2.0, 3.0, 4.0];
        let ask = Ask { layer: 1, ids: vec![5, 7], x: &x };
        let s = f.turn().unwrap().send(&ask).unwrap();
        std::thread::sleep(Duration::from_millis(60));
        let (y, t) = s.collect();
        assert_eq!(y.unwrap(), want(1, &[5, 7], &x));
        assert!(!t.waited && t.all >= 60.0 && t.send < t.all, "it was there before it was wanted: {t:?}");
        let (y, t) = f.turn().unwrap().send(&ask).unwrap().collect();
        assert_eq!(y.unwrap(), want(1, &[5, 7], &x));
        assert!(t.waited && (30.0..150.0).contains(&t.all), "{t:?}");
        let (y, t) = f.turn().unwrap().send(&ask).unwrap().collect();
        assert!(y.is_none() && t.all < 300.0, "past the deadline: {t:?}");
        assert!(f.turn().is_none(), "the late answer must not be taken for the next one");
    }
}
