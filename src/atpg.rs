//! Test pattern generation

use std::collections::{HashMap, HashSet};
use std::iter::zip;

use kdam::{tqdm, BarExt};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

use crate::equiv::{difference, prove_limited};
use crate::network::{stats, BinaryType, NaryType, TernaryType};
use crate::sim::incremental_sim::IncrementalSimulator;
use crate::sim::{detects_faults, detects_faults_multi_x, detects_faults_x, Fault};
use crate::{Gate, Network, Signal};

/// Expose flip_flops as inputs for ATPG
///
/// Flip-flop outputs are exposed are primary inputs. Flip-flop inputs, including
/// enable and reset, become primary outputs.
/// The new inputs and outputs are added after the original inputs, and their order
/// matches the order of the flip flops.
pub fn expose_dff(aig: &Network) -> Network {
    let mut ret = Network::new();
    ret.add_inputs(aig.nb_inputs());
    for i in 0..aig.nb_outputs() {
        ret.add_output(aig.output(i));
    }
    for i in 0..aig.nb_nodes() {
        if let Gate::Dff([d, en, res]) = aig.gate(i) {
            let new_input = ret.add_input();
            ret.add(Gate::Buf(new_input));
            ret.add_output(*d);
            if !en.is_constant() {
                ret.add_output(*en);
            }
            if !res.is_constant() {
                ret.add_output(*res);
            }
        } else {
            let g = aig.gate(i).clone();
            ret.add(g);
        }
    }
    ret.check();
    ret
}

/// Find a new test pattern for a specific fault using a SAT solver
///
/// Each gate may be in one of two cases:
///     * in the logic cone after the fault: those need to be duplicated with/without the fault
///     * elsewhere, where they don't need to be duplicated
/// To keep things simpler, we create the full network with/without the fault, and let basic
/// deduplication handle the rest.
/// Err(()) if the solver reached `limit` conflicts without an answer
fn find_pattern_detecting_fault(
    aig: &Network,
    fault: Fault,
    limit: Option<u32>,
) -> Result<Option<Vec<bool>>, ()> {
    assert!(aig.is_comb());

    let mut fault_aig = aig.clone();
    match fault {
        Fault::OutputStuckAtFault { gate, value } => {
            fault_aig.replace(gate, Gate::Buf(Signal::from(value)));
        }
        Fault::InputStuckAtFault { gate, input, value } => {
            let g =
                aig.gate(gate).remap_with_ind(
                    |s, i| {
                        if i == input {
                            Signal::from(value)
                        } else {
                            *s
                        }
                    },
                );
            fault_aig.replace(gate, g);
        }
    };

    let mut diff = difference(aig, &fault_aig);
    diff.make_canonical();
    diff.cleanup();
    let ret = prove_limited(&diff, limit)?;
    if let Some(pattern) = &ret {
        assert_eq!(detects_faults(aig, &pattern, &vec![fault]), vec![true]);
    }
    Ok(ret)
}

/// Extraction of the part of a network that matters to detect a given fault
///
/// A fault can only be seen at the outputs it reaches, and these only depend on their fanin.
/// Solving on this subnetwork gives the same answer as solving on the full network, without
/// copying the full network for each fault.
struct ConeExtractor {
    users: Vec<Vec<usize>>,
    outputs: Vec<Vec<usize>>,
}

impl ConeExtractor {
    fn from_aig(aig: &Network) -> ConeExtractor {
        let mut outputs = vec![Vec::new(); aig.nb_nodes()];
        for o in 0..aig.nb_outputs() {
            let s = aig.output(o);
            if s.is_var() {
                outputs[s.var() as usize].push(o);
            }
        }
        ConeExtractor {
            users: stats::gate_users(aig),
            outputs,
        }
    }

    /// Subnetwork with the same inputs and the remapped fault; None if no output is reachable
    fn extract(&self, aig: &Network, fault: Fault) -> Option<(Network, Fault)> {
        let start = match fault {
            Fault::OutputStuckAtFault { gate, .. } => gate,
            Fault::InputStuckAtFault { gate, .. } => gate,
        };
        let mut reached = HashSet::from([start]);
        let mut stack = vec![start];
        let mut outputs = Vec::new();
        while let Some(i) = stack.pop() {
            outputs.extend(&self.outputs[i]);
            for &j in &self.users[i] {
                if reached.insert(j) {
                    stack.push(j);
                }
            }
        }
        if outputs.is_empty() {
            return None;
        }
        outputs.sort();

        let mut cone = HashSet::new();
        for o in &outputs {
            let v = aig.output(*o).var() as usize;
            if cone.insert(v) {
                stack.push(v);
            }
        }
        while let Some(i) = stack.pop() {
            for s in aig.gate(i).dependencies() {
                if s.is_var() && cone.insert(s.var() as usize) {
                    stack.push(s.var() as usize);
                }
            }
        }

        // Increasing order keeps the topological order
        let mut nodes: Vec<usize> = cone.into_iter().collect();
        nodes.sort();
        let index: HashMap<usize, usize> = nodes.iter().enumerate().map(|(n, o)| (*o, n)).collect();
        let remap = |s: &Signal| -> Signal {
            if s.is_var() {
                Signal::from_var(index[&(s.var() as usize)] as u32) ^ s.is_inverted()
            } else {
                *s
            }
        };
        let mut sub = Network::new();
        sub.add_inputs(aig.nb_inputs());
        for i in &nodes {
            sub.add(aig.gate(*i).remap_with_ind(|s, _| remap(s)));
        }
        for o in &outputs {
            sub.add_output(remap(&aig.output(*o)));
        }
        let gate = index[&start];
        let sub_fault = match fault {
            Fault::OutputStuckAtFault { value, .. } => Fault::OutputStuckAtFault { gate, value },
            Fault::InputStuckAtFault { input, value, .. } => {
                Fault::InputStuckAtFault { gate, input, value }
            }
        };
        Some((sub, sub_fault))
    }
}

/// Dual-rail encoding of a signal: (is one, is zero); both false means unknown (X)
type Rails = (Signal, Signal);

fn rails_not(r: Rails) -> Rails {
    (r.1, r.0)
}

fn rails_nary(n: &mut Network, sigs: Vec<Signal>, tp: NaryType) -> Signal {
    if sigs.len() == 1 {
        sigs[0]
    } else {
        n.add(Gate::Nary(sigs.into(), tp))
    }
}

fn rails_and(n: &mut Network, ins: &[Rails]) -> Rails {
    let one = rails_nary(n, ins.iter().map(|r| r.0).collect(), NaryType::And);
    let zero = rails_nary(n, ins.iter().map(|r| r.1).collect(), NaryType::Or);
    (one, zero)
}

fn rails_or(n: &mut Network, ins: &[Rails]) -> Rails {
    let inv: Vec<Rails> = ins.iter().map(|r| rails_not(*r)).collect();
    rails_not(rails_and(n, &inv))
}

fn rails_xor2(n: &mut Network, a: Rails, b: Rails) -> Rails {
    let t1 = n.and(a.0, b.1);
    let t2 = n.and(a.1, b.0);
    let one = rails_nary(n, vec![t1, t2], NaryType::Or);
    let t3 = n.and(a.0, b.0);
    let t4 = n.and(a.1, b.1);
    let zero = rails_nary(n, vec![t3, t4], NaryType::Or);
    (one, zero)
}

fn rails_xor(n: &mut Network, ins: &[Rails]) -> Rails {
    let mut acc = ins[0];
    for r in &ins[1..] {
        acc = rails_xor2(n, acc, *r);
    }
    acc
}

fn rails_mux(n: &mut Network, s: Rails, a: Rails, b: Rails) -> Rails {
    let pick = |n: &mut Network, sa: Signal, sb: Signal, ab: Signal, bb: Signal| {
        let t1 = n.and(sa, ab);
        let t2 = n.and(sb, bb);
        let t3 = n.and(ab, bb);
        rails_nary(n, vec![t1, t2, t3], NaryType::Or)
    };
    let one = pick(n, s.0, s.1, a.0, b.0);
    let zero = pick(n, s.0, s.1, a.1, b.1);
    (one, zero)
}

/// Rails of a signal of `aig`, given the rails of its nodes
fn rails_of(node_rails: &[Rails], x: &[bool], s: Signal) -> Rails {
    let r = if s.is_constant() {
        (Signal::zero(), Signal::one())
    } else if s.is_input() {
        let i = s.input();
        if x[i as usize] {
            (Signal::zero(), Signal::zero())
        } else {
            let inp = Signal::from_input(i);
            (inp, !inp)
        }
    } else {
        node_rails[s.var() as usize]
    };
    if s.is_inverted() {
        rails_not(r)
    } else {
        r
    }
}

/// Add the dual-rail copy of a combinational network to `n`, optionally with a stuck-at fault
fn build_rails(n: &mut Network, aig: &Network, x: &[bool], fault: Option<Fault>) -> Vec<Rails> {
    let const_rails = |v: bool| -> Rails {
        if v {
            (Signal::one(), Signal::zero())
        } else {
            (Signal::zero(), Signal::one())
        }
    };
    let mut node_rails: Vec<Rails> = Vec::with_capacity(aig.nb_nodes());
    for i in 0..aig.nb_nodes() {
        let stuck_in = match fault {
            Some(Fault::InputStuckAtFault { gate, input, value }) if gate == i => {
                Some((input, value))
            }
            _ => None,
        };
        let deps: Vec<Rails> = aig
            .gate(i)
            .dependencies()
            .iter()
            .enumerate()
            .map(|(k, s)| match stuck_in {
                Some((sk, sv)) if sk == k => const_rails(sv),
                _ => rails_of(&node_rails, x, *s),
            })
            .collect();
        let r = match aig.gate(i) {
            Gate::Binary(_, BinaryType::And) | Gate::Ternary(_, TernaryType::And) => {
                rails_and(n, &deps)
            }
            Gate::Binary(_, BinaryType::Xor) | Gate::Ternary(_, TernaryType::Xor) => {
                rails_xor(n, &deps)
            }
            Gate::Ternary(_, TernaryType::Maj) => {
                let one = n.add(Gate::maj(deps[0].0, deps[1].0, deps[2].0));
                let zero = n.add(Gate::maj(deps[0].1, deps[1].1, deps[2].1));
                (one, zero)
            }
            Gate::Ternary(_, TernaryType::Mux) => rails_mux(n, deps[0], deps[1], deps[2]),
            Gate::Nary(_, tp) => match tp {
                NaryType::And => rails_and(n, &deps),
                NaryType::Or => rails_or(n, &deps),
                NaryType::Nand => rails_not(rails_and(n, &deps)),
                NaryType::Nor => rails_not(rails_or(n, &deps)),
                NaryType::Xor => rails_xor(n, &deps),
                NaryType::Xnor => rails_not(rails_xor(n, &deps)),
            },
            Gate::Buf(_) => deps[0],
            Gate::Dff(_) | Gate::Lut(_) => {
                panic!("X-aware ATPG supports combinational networks without LUTs")
            }
        };
        let r = match fault {
            Some(Fault::OutputStuckAtFault { gate, value }) if gate == i => const_rails(value),
            _ => r,
        };
        node_rails.push(r);
    }
    node_rails
}

/// Find a pattern that detects a fault with the inputs in `x` held unknown
///
/// Builds dual-rail good and faulty copies and asks the SAT solver for an assignment where
/// some output is known in both copies and differs. Values returned for X inputs are ignored.
fn find_pattern_detecting_fault_x(
    aig: &Network,
    x: &[bool],
    fault: Fault,
    limit: Option<u32>,
) -> Result<Option<Vec<bool>>, ()> {
    assert!(aig.is_comb());
    let mut n = Network::new();
    n.add_inputs(aig.nb_inputs());
    let good = build_rails(&mut n, aig, x, None);
    let bad = build_rails(&mut n, aig, x, Some(fault));
    let mut terms = Vec::new();
    for o in 0..aig.nb_outputs() {
        let s = aig.output(o);
        let g = rails_of(&good, x, s);
        let f = rails_of(&bad, x, s);
        terms.push(n.and(g.0, f.1));
        terms.push(n.and(g.1, f.0));
    }
    let d = n.add_canonical(Gate::Nary(terms.into(), NaryType::Or));
    n.add_output(d);
    n.make_canonical();
    n.cleanup();
    let ret = prove_limited(&n, limit)?;
    if let Some(pattern) = &ret {
        assert_eq!(detects_faults_x(aig, pattern, x, &vec![fault]), vec![true]);
    }
    Ok(ret)
}

/// Generate random patterns with a given number of timesteps
pub fn generate_random_seq_patterns(
    nb_inputs: usize,
    nb_timesteps: usize,
    nb_patterns: usize,
    seed: u64,
) -> Vec<Vec<Vec<bool>>> {
    let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
    let mut ret = Vec::new();
    for _ in 0..nb_patterns {
        let mut r1 = Vec::new();
        for _ in 0..nb_timesteps {
            let mut r2 = Vec::new();
            for _ in 0..nb_inputs {
                r2.push(rng.gen());
            }
            r1.push(r2);
        }
        ret.push(r1);
    }
    ret
}

/// Generate random combinatorial patterns
pub fn generate_random_comb_patterns(
    nb_inputs: usize,
    nb_patterns: usize,
    seed: u64,
) -> Vec<Vec<bool>> {
    let seq_patterns = generate_random_seq_patterns(nb_inputs, 1, nb_patterns, seed);
    seq_patterns.iter().map(|p| p[0].clone()).collect()
}

/// Fault detections of a contiguous block of patterns, stored sparsely
///
/// `entries` holds (fault index, mask) for faults detected by at least one pattern of the
/// block; bit `i` of the mask is pattern `start + i`. Blocks hold 1 to 64 patterns.
/// A dense `Vec<Vec<bool>>` (one byte per pattern and fault) needs ~11 GB for 86k patterns
/// and 127k faults; the sparse form only stores actual detections.
struct DetectionBlock {
    start: usize,
    len: usize,
    entries: Vec<(u32, u64)>,
}

/// Handling of the actual test pattern generation
struct TestPatternGenerator<'a> {
    aig: &'a Network,
    faults: Vec<Fault>,
    patterns: Vec<Vec<bool>>,
    pattern_detections: Vec<DetectionBlock>,
    detection: Vec<bool>,
    /// Number of faults proven undetectable by the SAT solver
    nb_undetectable: usize,
    /// Number of faults given up at the conflict limit: neither detected nor proven undetectable
    nb_aborted: usize,
    /// Conflict limit per SAT call; None for no limit
    conflict_limit: Option<u32>,
    /// Number of patterns simulated, including those dropped because they detect nothing new
    nb_generated: usize,
    rng: SmallRng,
    /// Two-valued simulator, kept between calls
    sim: IncrementalSimulator<'a>,
    /// Inputs held unknown (X); empty slice semantics: none
    x: Vec<bool>,
    has_x: bool,
}

impl<'a> TestPatternGenerator<'a> {
    pub fn nb_faults(&self) -> usize {
        self.faults.len()
    }

    pub fn nb_patterns(&self) -> usize {
        self.patterns.len()
    }

    pub fn nb_detected(&self) -> usize {
        self.detection.iter().filter(|b| **b).count()
    }

    /// Initialize the generator from a network and a seed
    pub fn from(
        aig: &'a Network,
        faults: Vec<Fault>,
        seed: u64,
        x: Vec<bool>,
    ) -> TestPatternGenerator {
        assert!(aig.is_topo_sorted());
        assert_eq!(x.len(), aig.nb_inputs());
        let nb_faults = faults.len();
        let has_x = x.iter().any(|b| *b);
        TestPatternGenerator {
            aig,
            faults: faults,
            patterns: Vec::new(),
            pattern_detections: Vec::new(),
            detection: vec![false; nb_faults],
            nb_undetectable: 0,
            nb_aborted: 0,
            conflict_limit: None,
            nb_generated: 0,
            rng: SmallRng::seed_from_u64(seed),
            sim: IncrementalSimulator::from_aig(aig),
            x,
            has_x,
        }
    }

    /// Record the detections of a block of `len` new patterns, given per-fault masks
    fn push_detections(&mut self, len: usize, masks: impl Iterator<Item = (usize, u64)>) {
        let start = self.patterns.len() - len;
        let entries = masks
            .filter(|(_, m)| *m != 0)
            .map(|(f, m)| (f as u32, m))
            .collect();
        self.pattern_detections.push(DetectionBlock {
            start,
            len,
            entries,
        });
    }

    /// Obtain all faults, or only the ones that are not yet detected, and their index
    pub fn get_faults(&self, check_already_detected: bool) -> (Vec<Fault>, Vec<usize>) {
        let mut faults = Vec::new();
        let mut indices = Vec::new();
        for (i, f) in self.faults.iter().enumerate() {
            if check_already_detected || !self.detection[i] {
                faults.push(*f);
                indices.push(i);
            }
        }
        (faults, indices)
    }

    /// Add a single pattern to the current set
    #[allow(dead_code)]
    pub fn add_single_pattern(&mut self, pattern: Vec<bool>, check_already_detected: bool) {
        let (faults, indices) = self.get_faults(check_already_detected);
        let detected = if self.has_x {
            detects_faults_x(self.aig, &pattern, &self.x, &faults)
        } else {
            detects_faults(self.aig, &pattern, &faults)
        };
        let mut det = Vec::new();
        for (i, d) in zip(indices, detected) {
            self.detection[i] |= d;
            if d {
                det.push((i, 1u64));
            }
        }
        self.patterns.push(pattern);
        self.push_detections(1, det.into_iter());
    }

    /// Add a single pattern and random variations to the current set
    pub fn add_random_patterns_from(&mut self, pattern: Vec<bool>, check_already_detected: bool) {
        let mut patterns = Vec::new();
        let num_rounds = 4; // Generate mostly 0s, with 1/16 values being ones
        for b in pattern {
            let mut val = if b { !0 } else { 0 };
            let mut change = !0;
            for _ in 0..num_rounds {
                change &= self.rng.gen::<u64>();
            }
            change &= !1; // Ensure that the first pattern is the original one
            val ^= change;
            patterns.push(val);
        }
        self.add_patterns(patterns, check_already_detected);
    }

    /// Add a new set of patterns to the current set
    pub fn add_patterns(&mut self, patterns: Vec<u64>, check_already_detected: bool) {
        let (faults, indices) = self.get_faults(check_already_detected);
        let detected = if self.has_x {
            detects_faults_multi_x(self.aig, &patterns, &self.x, &faults)
        } else {
            self.sim.run_initial(&patterns);
            faults.iter().map(|f| self.sim.detects_fault(*f)).collect()
        };
        let mut useful = 0u64;
        for (i, d) in zip(indices.iter(), detected.iter()) {
            self.detection[*i] |= *d != 0;
            useful |= *d;
        }
        self.nb_generated += 64;

        // Only keep patterns with at least one recorded detection: compression never selects
        // the others, and storing them dominates memory on large networks.
        let kept: Vec<u32> = (0..64).filter(|b| (useful >> b) & 1 != 0).collect();
        if kept.is_empty() {
            return;
        }
        for b in &kept {
            self.patterns
                .push(patterns.iter().map(|w| (w >> b) & 1 != 0).collect());
        }
        let compact = |m: u64| -> u64 {
            kept.iter()
                .enumerate()
                .fold(0, |acc, (i, b)| acc | (((m >> b) & 1) << i))
        };
        self.push_detections(
            kept.len(),
            zip(indices.into_iter(), detected.into_iter().map(compact)),
        );
    }

    /// Generate a random pattern and add it to the current set
    pub fn add_random_patterns(&mut self, check_already_detected: bool) {
        let pattern = (0..self.aig.nb_inputs())
            .map(|_| self.rng.gen::<u64>())
            .collect();
        self.add_patterns(pattern, check_already_detected);
    }

    /// Check consistency
    pub fn check(&self) {
        let mut next = 0;
        for b in &self.pattern_detections {
            assert_eq!(b.start, next);
            assert!(b.len >= 1 && b.len <= 64);
            for (f, m) in &b.entries {
                assert!((*f as usize) < self.nb_faults());
                assert!(b.len == 64 || *m >> b.len == 0);
            }
            next += b.len;
        }
        assert_eq!(next, self.patterns.len());
        for p in &self.patterns {
            assert_eq!(p.len(), self.aig.nb_inputs());
        }
        assert_eq!(self.detection.len(), self.nb_faults());
    }

    /// Compress the existing patterns to keep as few as possible.
    /// This is a minimum set cover problem.
    /// At the moment we solve it with a simple greedy algorithm,
    /// taking the pattern that detects the most new faults each time.
    pub fn compress_patterns(&mut self) {
        let mut progress = tqdm!(total = self.nb_detected());
        progress.set_description("Compression progress");
        progress
            .set_bar_format("{desc}{percentage:3.0}%|{animation}| [{elapsed}<{remaining}{postfix}]")
            .unwrap();
        progress.set_postfix(format!("patterns=-"));
        let mut remaining_to_detect = self.nb_detected();

        // Which patterns detect a given fault, and which faults a given pattern detects.
        // Blocks are in pattern order and entries in fault order, so both lists come out
        // sorted, exactly as the former dense scan produced them.
        let mut fault_to_patterns = vec![Vec::new(); self.nb_faults()];
        let mut pattern_to_faults = vec![Vec::new(); self.nb_patterns()];
        for b in &self.pattern_detections {
            for bit in 0..b.len {
                let p = b.start + bit;
                for (f, m) in &b.entries {
                    if (m >> bit) & 1 != 0 {
                        pattern_to_faults[p].push(*f as usize);
                    }
                }
            }
        }
        for (p, faults) in pattern_to_faults.iter().enumerate() {
            for f in faults {
                fault_to_patterns[*f].push(p);
            }
        }

        // How many new faults each pattern detects
        let mut nb_detected_by_pattern: Vec<_> =
            pattern_to_faults.iter().map(|v| v.len()).collect();
        assert_eq!(fault_to_patterns.len(), self.nb_faults());
        assert_eq!(pattern_to_faults.len(), self.nb_patterns());

        let mut selected_patterns = Vec::new();
        while remaining_to_detect > 0 {
            // Pick the pattern that detects the most faults
            let best_pattern = nb_detected_by_pattern
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.cmp(b))
                .map(|(index, _)| index)
                .unwrap();
            selected_patterns.push(best_pattern);
            remaining_to_detect -= nb_detected_by_pattern[best_pattern];
            progress.set_postfix(format!("patterns={}", selected_patterns.len()));
            progress
                .update(nb_detected_by_pattern[best_pattern])
                .unwrap();

            // Remove the faults detected by the pattern from consideration
            assert!(nb_detected_by_pattern[best_pattern] > 0);
            for f in &pattern_to_faults[best_pattern] {
                for p in &fault_to_patterns[*f] {
                    nb_detected_by_pattern[*p] -= 1;
                }
                // So we don't remove a fault twice
                fault_to_patterns[*f].clear();
            }
            assert_eq!(nb_detected_by_pattern[best_pattern], 0);
        }

        let mut new_patterns = Vec::new();
        let mut new_detections = Vec::new();
        for (i, p) in selected_patterns.into_iter().enumerate() {
            new_patterns.push(self.patterns[p].clone());
            new_detections.push(DetectionBlock {
                start: i,
                len: 1,
                entries: pattern_to_faults[p]
                    .iter()
                    .map(|f| (*f as u32, 1u64))
                    .collect(),
            });
        }
        self.patterns = new_patterns;
        self.pattern_detections = new_detections;
        println!();
    }

    pub fn detect_faults(&mut self) {
        let mut progress = tqdm!(total = self.nb_faults());
        progress.set_description("Detection progress");
        progress
            .set_bar_format("{desc}{percentage:3.0}%|{animation}| [{elapsed}<{remaining}{postfix}]")
            .unwrap();
        loop {
            let nb_detected_before = self.nb_detected();
            self.add_random_patterns(true);
            let nb_detected_after = self.nb_detected();
            progress.set_postfix(format!("patterns={}, unobservable=-", self.nb_generated));
            progress.update_to(self.nb_detected()).unwrap();
            if nb_detected_after == self.nb_faults() {
                break;
            }
            if ((nb_detected_after - nb_detected_before) as f64) < (0.01 * self.nb_faults() as f64)
            {
                break;
            }
        }
        progress
            .write(format!(
                "Generated {} random patterns, detecting {}/{} faults ({:.2}% coverage)",
                self.nb_generated,
                self.nb_detected(),
                self.nb_faults(),
                100.0 * (self.nb_detected() as f64) / (self.nb_faults() as f64)
            ))
            .unwrap();
        let cones = ConeExtractor::from_aig(self.aig);
        let mut unobservable = 0;
        let mut aborted = 0;
        let limit = self.conflict_limit;
        for i in 0..self.nb_faults() {
            if self.detection[i] {
                continue;
            }
            let p = match cones.extract(self.aig, self.faults[i]) {
                None => Ok(None),
                Some((sub, fault)) => {
                    if self.has_x {
                        find_pattern_detecting_fault_x(&sub, &self.x, fault, limit)
                    } else {
                        find_pattern_detecting_fault(&sub, fault, limit)
                    }
                }
            };
            match p {
                Ok(Some(pattern)) => self.add_random_patterns_from(pattern, false),
                Ok(None) => unobservable += 1,
                // The fault may still be detected by a pattern found for a later fault
                Err(()) => aborted += 1,
            }
            progress.set_postfix(format!(
                "patterns={} unobservable={} aborted={}",
                self.nb_generated, unobservable, aborted
            ));
            progress
                .update_to(self.nb_detected() + unobservable + aborted)
                .unwrap();
        }
        self.nb_undetectable = unobservable;
        // Count only aborted faults that no later pattern detected
        self.nb_aborted = self.nb_faults() - self.nb_detected() - unobservable;
        println!(
            "Proven undetectable{}: {} faults",
            if self.has_x { " under X rules" } else { "" },
            unobservable
        );
        if limit.is_some() {
            println!(
                "Aborted at the conflict limit, neither detected nor proven undetectable: {} faults",
                self.nb_aborted
            );
        }
        progress
            .write(format!(
                "Generated {} patterns total, detecting {}/{} faults ({:.2}% coverage)",
                self.nb_generated,
                self.nb_detected(),
                self.nb_faults(),
                100.0 * (self.nb_detected() as f64) / (self.nb_faults() as f64)
            ))
            .unwrap();
        println!();
    }
}

/// Result of combinatorial test pattern generation
pub struct TestPatterns {
    /// Compacted patterns
    pub patterns: Vec<Vec<bool>>,
    /// Number of targeted faults
    pub nb_faults: usize,
    /// Number of faults detected by the patterns
    pub nb_detected: usize,
    /// Number of faults proven undetectable; with X inputs, only under three-valued rules
    pub nb_undetectable: usize,
    /// Number of faults given up at the conflict limit
    pub nb_aborted: usize,
}

impl TestPatterns {
    /// Whether every targeted fault is either detected or proven undetectable
    pub fn is_complete(&self) -> bool {
        self.nb_detected + self.nb_undetectable + self.nb_aborted == self.nb_faults
    }
}

/// Generate combinatorial test patterns
///
/// This will generate random test patterns, then try to exercize the remaining faults
/// using a SAT solver. The network needs to be combinatorial.
pub fn generate_comb_test_patterns(
    aig: &Network,
    seed: u64,
    with_redundant_faults: bool,
) -> Vec<Vec<bool>> {
    let x = vec![false; aig.nb_inputs()];
    generate_comb_test_patterns_x(aig, seed, with_redundant_faults, &x, None).patterns
}

/// Generate combinatorial test patterns with some inputs held unknown (X)
///
/// Inputs flagged in `x` take no value during test (for example floating pre-bond
/// cross-die signals). Simulation is three-valued and the SAT miter dual-rail, so every
/// pattern kept detects its faults whatever the unknown inputs carry.
pub fn generate_comb_test_patterns_x(
    aig: &Network,
    seed: u64,
    with_redundant_faults: bool,
    x: &[bool],
    conflict_limit: Option<u32>,
) -> TestPatterns {
    assert!(aig.is_comb());
    let faults = Fault::all(aig);
    let unique_faults = Fault::all_unique(aig);

    println!(
        "Analyzing network with {} inputs ({} held at X), {} outputs, {} gates, {} possible faults, {} unique faults",
        aig.nb_inputs(),
        x.iter().filter(|b| **b).count(),
        aig.nb_outputs(),
        aig.nb_nodes(),
        faults.len(),
        unique_faults.len(),
    );

    let targets = if with_redundant_faults {
        faults
    } else {
        unique_faults
    };
    generate_comb_test_patterns_for(aig, seed, targets, x, conflict_limit)
}

/// Generate combinatorial test patterns for a given list of target faults
///
/// Only these faults are targeted, by random patterns then SAT; patterns are kept only if they
/// detect one of them. Used to grade a fault sample without running ATPG on every fault.
pub fn generate_comb_test_patterns_for(
    aig: &Network,
    seed: u64,
    mut targets: Vec<Fault>,
    x: &[bool],
    conflict_limit: Option<u32>,
) -> TestPatterns {
    assert!(aig.is_comb());
    targets.sort();
    targets.dedup();
    let mut gen = TestPatternGenerator::from(aig, targets, seed, x.to_vec());
    gen.conflict_limit = conflict_limit;
    gen.detect_faults();
    gen.check();
    gen.compress_patterns();
    gen.check();
    println!(
        "Kept {} patterns, detecting {}/{} faults ({:.2}% coverage)",
        gen.nb_patterns(),
        gen.nb_detected(),
        gen.nb_faults(),
        100.0 * (gen.nb_detected() as f64) / (gen.nb_faults() as f64)
    );
    TestPatterns {
        nb_faults: gen.nb_faults(),
        nb_detected: gen.nb_detected(),
        nb_undetectable: gen.nb_undetectable,
        nb_aborted: gen.nb_aborted,
        patterns: gen.patterns,
    }
}

/// Analyze combinatorial test patterns
///
/// This will show the coverage obtained by these test patterns. The network needs to be combinatorial.
pub fn report_comb_test_patterns(
    aig: &Network,
    patterns: Vec<Vec<bool>>,
    with_redundant_faults: bool,
) {
    assert!(aig.is_comb());
    let faults = Fault::all(aig);
    let unique_faults = Fault::all_unique(aig);

    println!(
        "Analyzing network with {} inputs, {} outputs, {} gates, {} possible faults, {} unique faults",
        aig.nb_inputs(),
        aig.nb_outputs(),
        aig.nb_nodes(),
        faults.len(),
        unique_faults.len(),
    );

    let mut gen = TestPatternGenerator::from(
        aig,
        if with_redundant_faults {
            faults.clone()
        } else {
            unique_faults.clone()
        },
        0,
        vec![false; aig.nb_inputs()],
    );
    for pattern in tqdm!(patterns.iter()) {
        // TODO: make it faster by using multi-pattern simulation
        gen.add_single_pattern(pattern.clone(), false);
    }

    println!(
        "Analyzed {} patterns, detecting {}/{} faults ({:.2}% coverage)",
        gen.nb_patterns(),
        gen.nb_detected(),
        gen.nb_faults(),
        100.0 * (gen.nb_detected() as f64) / (gen.nb_faults() as f64)
    );
}

/// Exhaustive checks on small random networks: six inputs, so one 64-bit word holds all patterns
#[cfg(test)]
mod tests {
    use super::*;

    /// Word of each of the six inputs over all 64 patterns
    const ALL: [u64; 6] = [
        0xaaaa_aaaa_aaaa_aaaa,
        0xcccc_cccc_cccc_cccc,
        0xf0f0_f0f0_f0f0_f0f0,
        0xff00_ff00_ff00_ff00,
        0xffff_0000_ffff_0000,
        0xffff_ffff_0000_0000,
    ];

    /// Random network; signals may be inverted, reused, or also be outputs
    fn random_network(rng: &mut SmallRng) -> Network {
        let mut aig = Network::new();
        aig.add_inputs(6);
        let mut sigs: Vec<Signal> = (0..6).map(Signal::from_input).collect();
        for _ in 0..rng.gen_range(1..12) {
            let mut pick = || sigs[rng.gen_range(0..sigs.len())] ^ rng.gen::<bool>();
            let (a, b, c) = (pick(), pick(), pick());
            let nary = [
                NaryType::And,
                NaryType::Or,
                NaryType::Nand,
                NaryType::Nor,
                NaryType::Xor,
                NaryType::Xnor,
            ];
            let gate = match rng.gen_range(0..12) {
                0 => Gate::and(a, b),
                1 => Gate::xor(a, b),
                2 => Gate::Ternary([a, b, c], TernaryType::And),
                3 => Gate::Ternary([a, b, c], TernaryType::Xor),
                4 => Gate::Ternary([a, b, c], TernaryType::Mux),
                5 => Gate::maj(a, b, c),
                6 => Gate::Buf(a),
                k => Gate::Nary(Box::new([a, b, c]), nary[(k - 7) % nary.len()]),
            };
            sigs.push(aig.add(gate));
        }
        let last = sigs.len() - 1;
        aig.add_output(sigs[last]);
        for _ in 0..rng.gen_range(0..3) {
            aig.add_output(sigs[rng.gen_range(6..sigs.len())] ^ rng.gen::<bool>());
        }
        aig
    }

    fn tests_of(aig: &Network, faults: &Vec<Fault>) -> Vec<u64> {
        let mut sim = IncrementalSimulator::from_aig(aig);
        sim.run_initial(&ALL.to_vec());
        faults.iter().map(|f| sim.detects_fault(*f)).collect()
    }

    /// Each testable fault that is skipped needs a kept, testable fault whose tests all detect it.
    /// Otherwise a complete test set for the kept faults can miss it.
    #[test]
    fn test_skipped_faults_are_covered() {
        let mut rng = SmallRng::seed_from_u64(1);
        for _ in 0..3000 {
            let aig = random_network(&mut rng);
            let kept = Fault::all_unique(&aig);
            let kept_tests = tests_of(&aig, &kept);
            let all = Fault::all(&aig);
            for (f, t) in zip(all.iter(), tests_of(&aig, &all)) {
                let covered = kept_tests.iter().any(|k| *k != 0 && k & !t == 0);
                assert!(
                    t == 0 || covered,
                    "{f:?} is testable but not covered in\n{aig}"
                );
            }
        }
    }

    /// The SAT search on the fault cone finds a test exactly when one exists
    #[test]
    fn test_cone_search_is_exact() {
        let mut rng = SmallRng::seed_from_u64(2);
        for _ in 0..60 {
            let aig = random_network(&mut rng);
            let cones = ConeExtractor::from_aig(&aig);
            let all = Fault::all(&aig);
            for (f, t) in zip(all.iter(), tests_of(&aig, &all)) {
                let found = cones
                    .extract(&aig, *f)
                    .and_then(|(sub, sf)| find_pattern_detecting_fault(&sub, sf, None).unwrap());
                assert_eq!(found.is_some(), t != 0, "{f:?} in\n{aig}");
                if let Some(p) = found {
                    assert_eq!(detects_faults(&aig, &p, &vec![*f]), vec![true]);
                }
            }
        }
    }

    /// X simulation never claims a detection that depends on the X inputs, and the X-aware search
    /// finds a test exactly when X simulation has one
    #[test]
    fn test_x_is_sound_and_search_is_exact() {
        let mut rng = SmallRng::seed_from_u64(3);
        for _ in 0..60 {
            let aig = random_network(&mut rng);
            let x: Vec<bool> = (0..6).map(|_| rng.gen_range(0..3) == 0).collect();
            let xbits = (0..6).filter(|i| x[*i]).fold(0usize, |a, i| a | 1 << i);
            let cones = ConeExtractor::from_aig(&aig);
            let all = Fault::all(&aig);
            let known = tests_of(&aig, &all);
            let with_x = detects_faults_multi_x(&aig, &ALL.to_vec(), &x, &all);
            for ((f, t), tx) in zip(zip(all.iter(), known), with_x) {
                for p in (0..64usize).filter(|p| (tx >> p) & 1 != 0) {
                    for q in (0..64usize).filter(|q| q & !xbits == p & !xbits) {
                        assert!((t >> q) & 1 != 0, "{f:?} pattern {q} X {x:?} in\n{aig}");
                    }
                }
                let found = cones.extract(&aig, *f).and_then(|(sub, sf)| {
                    find_pattern_detecting_fault_x(&sub, &x, sf, None).unwrap()
                });
                assert_eq!(found.is_some(), tx != 0, "{f:?} X {x:?} in\n{aig}");
            }
        }
    }

    /// With a conflict limit, every fault is detected, proven undetectable or aborted, and the
    /// patterns still detect what they claim. Without one, nothing is aborted.
    #[test]
    fn test_conflict_limit_accounts_for_every_fault() {
        let mut rng = SmallRng::seed_from_u64(4);
        for _ in 0..200 {
            let aig = random_network(&mut rng);
            let x: Vec<bool> = (0..6).map(|_| rng.gen_range(0..4) == 0).collect();
            for limit in [None, Some(0), Some(1)] {
                let r = generate_comb_test_patterns_x(&aig, 1, false, &x, limit);
                assert!(r.is_complete());
                if limit.is_none() {
                    assert_eq!(r.nb_aborted, 0);
                }
                let faults = Fault::all_unique(&aig);
                let mut seen = vec![false; faults.len()];
                for p in &r.patterns {
                    for (s, d) in zip(seen.iter_mut(), detects_faults_x(&aig, p, &x, &faults)) {
                        *s |= d;
                    }
                }
                assert_eq!(seen.iter().filter(|d| **d).count(), r.nb_detected);
            }
        }
    }

    /// The pattern found by the solver must be among those simulated
    #[test]
    fn test_solver_pattern_is_kept() {
        // A 6-input AND needs one exact pattern for its output stuck-at 0
        let mut aig = Network::new();
        aig.add_inputs(6);
        let ins: Vec<Signal> = (0..6).map(Signal::from_input).collect();
        let g = aig.add(Gate::Nary(ins.into(), NaryType::And));
        aig.add_output(g);
        let fault = Fault::OutputStuckAtFault {
            gate: 0,
            value: false,
        };
        for seed in 0..50 {
            let mut gen = TestPatternGenerator::from(&aig, vec![fault], seed, vec![false; 6]);
            gen.add_random_patterns_from(vec![true; 6], false);
            assert_eq!(gen.nb_detected(), 1);
            assert!(gen.patterns.contains(&vec![true; 6]));
        }
    }
}
