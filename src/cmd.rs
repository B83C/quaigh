//! Command line interface

use crate::atpg::{
    expose_dff, generate_comb_test_patterns_for, generate_comb_test_patterns_x,
    generate_random_seq_patterns, report_comb_test_patterns,
};
use crate::equiv::check_equivalence_bounded;
use crate::io::{read_network_file, read_pattern_file, write_network_file, write_pattern_file};
use crate::optim;
use crate::sim::simulate;
use crate::sim::Fault;
use crate::{Network, Signal};
use clap::{Args, Parser, Subcommand};
use std::path::PathBuf;

/// Command line arguments
#[derive(Parser)]
#[command(author, version, about, long_about = None)]
#[command(propagate_version = true)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

/// Command line arguments
#[derive(Subcommand)]
pub enum Commands {
    /// Show statistics about a logic network
    ///
    /// Will print statistics on the number of inputs, outputs and gates in the network.
    #[clap()]
    Show(ShowArgs),

    /// Optimize a logic network
    ///
    /// At the moment this is simple constant propagation and deduplication,
    /// but will grow in power over time.
    #[clap(visible_alias = "opt")]
    Optimize(OptArgs),

    /// Simulate a logic network
    ///
    /// This uses the same test pattern format as Atalanta, with one bit per input:
    ///    1: 00011101
    ///    2: 01110000
    #[clap(visible_alias = "sim")]
    Simulate(SimulateArgs),

    /// Test pattern generation for a logic network
    ///
    /// Generate patterns to find all possible faults in a design, assuming
    /// that the primary inputs, outputs and flip-flops can be scanned.
    /// Full fault coverage is achieved using a SAT solver.
    ///
    /// Fault types are:
    ///   * Output stuck-at fault, where the output of the gate is stuck at a constant value
    ///   * Input stuck-at fault, where the input of the gate is stuck at a constant value
    #[clap()]
    Atpg(AtpgArgs),

    /// Analyze the results of test pattern generation
    #[clap(hide = true)]
    AtpgReport(AtpgReportArgs),

    /// Check equivalence between two logic networks
    ///
    /// The command will fail if the two networks are not equivalent, and will output the
    /// failing test pattern.
    #[clap(visible_alias = "equiv")]
    CheckEquivalence(EquivArgs),

    /// Read a logic network and write it in another format
    #[clap()]
    Convert(ConvertArgs),
}

/// Command arguments for equivalence checking
#[derive(Args)]
pub struct EquivArgs {
    /// First network to compare
    file1: PathBuf,
    /// Second network to compare
    file2: PathBuf,

    /// Number of clock cycles considered
    #[arg(short = 'c', long, default_value_t = 1)]
    num_cycles: usize,

    /// Use only the Sat solver, skipping internal optimizations
    #[arg(long)]
    sat_only: bool,
}

impl EquivArgs {
    pub fn run(&self) {
        let aig1 = read_network_file(&self.file1);
        let aig2 = read_network_file(&self.file2);
        if aig1.nb_inputs() != aig2.nb_inputs() {
            println!(
                "Different number of inputs: {} vs {}. Networks are not equivalent",
                aig1.nb_inputs(),
                aig2.nb_inputs()
            );
            std::process::exit(1);
        }
        if aig1.nb_outputs() != aig2.nb_outputs() {
            println!(
                "Different number of outputs: {} vs {}. Networks are not equivalent",
                aig1.nb_outputs(),
                aig2.nb_outputs()
            );
            std::process::exit(1);
        }
        let res = check_equivalence_bounded(&aig1, &aig2, self.num_cycles, !self.sat_only);
        let is_comb = aig1.is_comb() && aig2.is_comb();
        match res {
            Err(err) => {
                println!("Networks are not equivalent");
                println!("Test pattern:");
                // TODO: extract the names here
                for v in err {
                    print!("\t");
                    for b in v {
                        print!("{}", if b { "0" } else { "1" });
                    }
                    println!();
                }
                std::process::exit(1);
            }
            Ok(()) => {
                if is_comb {
                    println!("Networks are equivalent");
                } else {
                    println!("Networks are equivalent up to {} cycles", self.num_cycles);
                }
                std::process::exit(0);
            }
        }
    }
}

/// Command arguments for optimization
#[derive(Args)]
pub struct OptArgs {
    /// Network to optimize
    file: PathBuf,

    /// Output file for optimized network
    #[arg(short = 'o', long)]
    output: PathBuf,

    /// Effort level
    #[arg(long, default_value_t = 1)]
    effort: u64,

    /// Seed for randomized algorithms
    #[arg(long)]
    seed: Option<u64>,
}

impl OptArgs {
    pub fn run(&self) {
        let mut aig = read_network_file(&self.file);
        if let Some(s) = self.seed {
            aig.shuffle(s);
        }
        aig.cleanup();
        aig.make_canonical();
        optim::share_logic(&mut aig, 64);
        for _ in 0..self.effort {
            optim::infer_xor_mux(&mut aig);
            optim::infer_dffe(&mut aig);
            optim::share_logic(&mut aig, 64);
        }
        write_network_file(&self.output, &aig);
    }
}

/// Command arguments for network informations
#[derive(Args)]
pub struct ShowArgs {
    /// Network to show
    file: PathBuf,
}

impl ShowArgs {
    pub fn run(&self) {
        use crate::network::stats::stats;
        let aig = read_network_file(&self.file);
        println!("Network stats:\n{}\n\n", stats(&aig));
    }
}

/// Command arguments for file conversion
#[derive(Args)]
pub struct ConvertArgs {
    /// Network to convert
    file: PathBuf,

    /// Destination file
    destination: PathBuf,
}

impl ConvertArgs {
    pub fn run(&self) {
        let aig = read_network_file(&self.file);
        write_network_file(&self.destination, &aig);
    }
}

/// Command arguments for simulation
#[derive(Args)]
pub struct SimulateArgs {
    /// Network to simulate
    network: PathBuf,

    /// Input patterns file
    #[arg(short = 'i', long)]
    input: PathBuf,

    /// Output file for output patterns
    #[arg(short = 'o', long)]
    output: PathBuf,

    /// Expose flip-flops as primary inputs. Used after test pattern generation
    #[arg(long)]
    expose_ff: bool,
}

impl SimulateArgs {
    pub fn run(&self) {
        let mut aig = read_network_file(&self.network);
        if self.expose_ff {
            aig = expose_dff(&aig);
        }
        let input_values = read_pattern_file(&self.input);
        let mut output_values = Vec::new();
        for pattern in &input_values {
            output_values.push(simulate(&aig, pattern));
        }
        write_pattern_file(&self.output, &output_values);
    }
}

/// Command arguments for test pattern generation
#[derive(Args)]
pub struct AtpgArgs {
    /// Network to write test patterns for
    network: PathBuf,

    /// Output file for test patterns
    #[arg(short = 'o', long)]
    output: PathBuf,

    /// Random seed for test pattern generation
    #[arg(long, default_value_t = 1)]
    seed: u64,

    /// Attempt to generate sequential patterns (random only)
    #[arg(short = 'c', long)]
    num_cycles: Option<usize>,

    /// Number of random patterns to generate
    #[arg(short = 'r', long)]
    num_random: Option<usize>,

    /// Do not remove redundant faults beforehand
    #[arg(long, default_value_t = false)]
    with_redundant_faults: bool,

    /// File listing input names (one per line) that are unknown (X) during test
    ///
    /// Only for combinational .bench networks. Simulation becomes three-valued and the
    /// SAT search dual-rail, so patterns detect faults whatever these inputs carry.
    #[arg(long)]
    x_inputs: Option<PathBuf>,

    /// Give up on a fault after this many SAT conflicts; such faults are reported as aborted
    #[arg(long)]
    conflict_limit: Option<u32>,

    /// Target only the stuck-at faults listed in this file, one per line, by .bench net name:
    /// `<net> <value>` for a stem fault, `<gate> <pin> <value>` for a fault on input `pin`
    /// (0-based) of `gate`. A stem fault on a primary input is targeted on each pin it feeds.
    ///
    /// Patterns then detect the listed faults only: use it to grade a fault sample, not to
    /// produce a complete test set.
    #[arg(long)]
    faults_file: Option<PathBuf>,
}

/// Target faults listed by net name in `file`, for the .bench network read with `names`
fn read_target_faults(
    aig: &Network,
    names: &std::collections::HashMap<String, Signal>,
    file: &PathBuf,
) -> Vec<Fault> {
    let mut users: Vec<Vec<(usize, usize)>> = vec![Vec::new(); aig.nb_inputs()];
    for g in 0..aig.nb_nodes() {
        for (k, d) in aig.gate(g).dependencies().iter().enumerate() {
            if d.is_input() {
                users[d.input() as usize].push((g, k));
            }
        }
    }
    let lit = |s: &Signal, v: bool| v ^ s.is_inverted();
    let mut ret = Vec::new();
    let text = std::fs::read_to_string(file).expect("cannot read the fault list");
    for line in text.lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.is_empty() {
            continue;
        }
        let net = names
            .get(p[0])
            .unwrap_or_else(|| panic!("unknown net {} in the fault list", p[0]));
        let value = p[p.len() - 1] == "1";
        match p.len() {
            2 => {
                if net.is_var() {
                    ret.push(Fault::OutputStuckAtFault {
                        gate: net.var() as usize,
                        value: lit(net, value),
                    });
                } else if net.is_input() {
                    for (g, k) in &users[net.input() as usize] {
                        let d = aig.gate(*g).dependencies()[*k];
                        ret.push(Fault::InputStuckAtFault {
                            gate: *g,
                            input: *k,
                            value: lit(&d, value),
                        });
                    }
                }
            }
            3 => {
                assert!(net.is_var(), "{} is not a gate", p[0]);
                let gate = net.var() as usize;
                let input: usize = p[1].parse().expect("bad pin number");
                let d = aig.gate(gate).dependencies()[input];
                if !d.is_constant() {
                    ret.push(Fault::InputStuckAtFault {
                        gate,
                        input,
                        value: lit(&d, value),
                    });
                }
            }
            _ => panic!("bad line in the fault list: {line}"),
        }
    }
    ret
}

/// Mask of inputs listed by name in `x_file`, in the INPUT order of a .bench network
fn read_x_inputs(network: &PathBuf, x_file: &PathBuf, nb_inputs: usize) -> Vec<bool> {
    use std::collections::HashSet;
    let names: HashSet<String> = std::fs::read_to_string(x_file)
        .expect("cannot read the X input list")
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    let text = std::fs::read_to_string(network).expect("cannot read the network");
    let mut mask = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t
            .strip_prefix("INPUT(")
            .or_else(|| t.strip_prefix("PINPUT("))
        {
            let name = rest.trim_end_matches(')').trim();
            mask.push(names.contains(name));
        }
    }
    assert_eq!(
        mask.len(),
        nb_inputs,
        "--x-inputs needs a .bench network with one INPUT line per input"
    );
    let found = mask.iter().filter(|b| **b).count();
    assert_eq!(
        found,
        names.len(),
        "some names in the X input list are not inputs"
    );
    mask
}

impl AtpgArgs {
    pub fn run(&self) {
        let (mut aig, targets) = match &self.faults_file {
            Some(f) => {
                let file = std::fs::File::open(&self.network).expect("cannot open the network");
                let (aig, names) = crate::io::read_bench_with_names(file)
                    .expect("--faults-file needs a .bench network");
                assert!(aig.is_comb(), "--faults-file needs a combinational network");
                let t = read_target_faults(&aig, &names, f);
                (aig, Some(t))
            }
            None => (read_network_file(&self.network), None),
        };

        if self.num_cycles.is_none() && self.num_random.is_none() {
            let x = match &self.x_inputs {
                Some(f) => {
                    assert!(aig.is_comb(), "--x-inputs needs a combinational network");
                    read_x_inputs(&self.network, f, aig.nb_inputs())
                }
                None => vec![false; aig.nb_inputs()],
            };
            if !aig.is_comb() {
                println!("Exposing flip-flops for a sequential network");
                aig = expose_dff(&aig);
            }
            let x = if x.len() == aig.nb_inputs() {
                x
            } else {
                vec![false; aig.nb_inputs()]
            };
            let result = match targets {
                Some(t) => {
                    println!("Targeting {} listed faults", t.len());
                    generate_comb_test_patterns_for(&aig, self.seed, t, &x, self.conflict_limit)
                }
                None => generate_comb_test_patterns_x(
                    &aig,
                    self.seed,
                    self.with_redundant_faults,
                    &x,
                    self.conflict_limit,
                ),
            };
            // Save the patterns before checking the result, so that a long run is never lost
            let seq_patterns = result.patterns.iter().map(|p| vec![p.clone()]).collect();
            write_pattern_file(&self.output, &seq_patterns);
            if !result.is_complete() {
                eprintln!(
                    "Error: {} faults are neither detected nor proven undetectable. This is a bug; the patterns were saved.",
                    result.nb_faults - result.nb_detected - result.nb_undetectable
                );
                std::process::exit(1);
            }
        } else {
            println!("Generating only random patterns for multiple cycles");
            let nb_timesteps = self.num_cycles.unwrap_or(1);
            let nb_patterns = self.num_random.unwrap_or(4 * (aig.nb_inputs() + 1));
            let seq_patterns =
                generate_random_seq_patterns(aig.nb_inputs(), nb_timesteps, nb_patterns, self.seed);
            write_pattern_file(&self.output, &seq_patterns);
        }
    }
}

/// Command arguments for test pattern generation report
#[derive(Args)]
pub struct AtpgReportArgs {
    /// Network to analyze
    network: PathBuf,

    /// Test pattern file
    patterns: PathBuf,

    /// Do not remove redundant faults beforehand
    #[arg(long, default_value_t = false)]
    with_redundant_faults: bool,
}

impl AtpgReportArgs {
    pub fn run(&self) {
        let mut aig = read_network_file(&self.network);

        if !aig.is_comb() {
            println!("Exposing flip-flops for a sequential network");
            aig = expose_dff(&aig);
        }
        let seq_patterns = read_pattern_file(&self.patterns);
        let patterns = seq_patterns.iter().map(|p| p[0].clone()).collect();
        report_comb_test_patterns(&aig, patterns, self.with_redundant_faults);
    }
}
