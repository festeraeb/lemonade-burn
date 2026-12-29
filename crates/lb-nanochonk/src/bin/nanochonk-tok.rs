//! nanochonk-tok MODEL.gguf LINES.txt [EXPECT.txt]: the ids of every line of LINES.txt (the two characters `\n` stand for a
//! line end, as in `ref_logits tok`), one line of ids each. With EXPECT.txt (what `ref_logits MODEL tok LINES.txt EXPECT.txt`
//! wrote with llama.cpp) it prints how many lines agree and every line that does not, and ends with status 1 if any differs.

use anyhow::{anyhow, Result};
use lb_gguf::Gguf;
use lb_nanochonk::tokenizer;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        return Err(anyhow!("usage: nanochonk-tok MODEL.gguf LINES.txt [EXPECT.txt]"));
    }
    let g = Gguf::open(std::path::Path::new(&a[1])).map_err(|e| anyhow!("{}: {e:?}", a[1]))?;
    let tk = tokenizer::from_gguf(&g)?;
    let lines = std::fs::read_to_string(&a[2])?;
    let expect: Option<Vec<String>> = a.get(3).map(|p| std::fs::read_to_string(p).map(|t| t.lines().map(str::to_string).collect())).transpose()?;
    let (mut same, mut n) = (0, 0);
    for (i, line) in lines.lines().enumerate() {
        let text = line.replace("\\n", "\n");
        let ids = tokenizer::encode(&tk, &text)?;
        let ours = ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ");
        n += 1;
        match &expect {
            None => println!("{ours}"),
            Some(e) => {
                let theirs = e.get(i).map(String::as_str).unwrap_or("");
                if ours == theirs {
                    same += 1;
                    let back = tokenizer::decode(&tk, &ids)?;
                    if back != text && !text.contains('[') && !text.contains('<') {
                        println!("line {}: the ids agree but our decode gives {back:?} for {text:?}", i + 1);
                    }
                } else {
                    println!("line {} differs: {line:?}\n  ours      {ours}\n  llama.cpp {theirs}", i + 1);
                }
            }
        }
    }
    if expect.is_some() {
        println!("{same} of {n} lines give the same ids as llama.cpp");
        if same != n {
            std::process::exit(1);
        }
    }
    Ok(())
}
