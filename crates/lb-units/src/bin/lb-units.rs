//! `lb-units` prints the compute units of this machine; `lb-units --json` for programs.
fn main() {
    let units = lb_units::probe();
    if std::env::args().any(|a| a == "--json") {
        println!("{}", serde_json::to_string_pretty(&units).unwrap());
        return;
    }
    println!("{} unit(s) on this machine", units.len());
    for u in &units {
        println!("{:<10} {:<5} {:<8} {}", u.id, u.class, u.maker, u.name);
        println!("           takes: {}; computes in {}", u.takes.join(", "), u.precision.join(", "));
        if !u.also.is_empty() {
            println!("           also reachable as: {}", u.also.join(", "));
        }
        println!("           {}", u.note);
    }
}
