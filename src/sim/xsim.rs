//! Three-valued (0/1/X) bit-parallel simulation with stuck-at fault injection
//!
//! Each signal holds two 64-bit words: `one` has a bit set where the signal is 1 and `zero`
//! where it is 0; a bit clear in both is unknown (X). Inputs marked as X stay unknown for every
//! pattern. A fault is detected by a pattern when some output has a known value in the good
//! circuit and the opposite known value in the faulty circuit, so detection holds whatever
//! values the unknown inputs take.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::Fault;
use crate::network::{BinaryType, NaryType, TernaryType};
use crate::{Gate, Network, Signal};

/// Three-valued bit-parallel value
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V3 {
    /// Bits where the value is 1
    pub one: u64,
    /// Bits where the value is 0
    pub zero: u64,
}

impl V3 {
    /// Constant 0 in every pattern
    pub const ZERO: V3 = V3 { one: 0, zero: !0 };
    /// Constant 1 in every pattern
    pub const ONE: V3 = V3 { one: !0, zero: 0 };
    /// Unknown in every pattern
    pub const X: V3 = V3 { one: 0, zero: 0 };

    /// Constant value in every pattern
    pub fn from_bool(b: bool) -> V3 {
        if b {
            V3::ONE
        } else {
            V3::ZERO
        }
    }

    /// Known value given as one word per pattern bit
    pub fn from_word(w: u64) -> V3 {
        V3 { one: w, zero: !w }
    }

    fn not(self) -> V3 {
        V3 {
            one: self.zero,
            zero: self.one,
        }
    }

    fn and(self, o: V3) -> V3 {
        V3 {
            one: self.one & o.one,
            zero: self.zero | o.zero,
        }
    }

    fn or(self, o: V3) -> V3 {
        V3 {
            one: self.one | o.one,
            zero: self.zero & o.zero,
        }
    }

    fn xor(self, o: V3) -> V3 {
        V3 {
            one: (self.one & o.zero) | (self.zero & o.one),
            zero: (self.one & o.one) | (self.zero & o.zero),
        }
    }

    fn maj(a: V3, b: V3, c: V3) -> V3 {
        let m = |x: u64, y: u64, z: u64| (y & z) | (x & (y | z));
        V3 {
            one: m(a.one, b.one, c.one),
            zero: m(a.zero, b.zero, c.zero),
        }
    }

    /// Multiplexer s ? a : b, known when both data inputs agree even if s is unknown
    fn mux(s: V3, a: V3, b: V3) -> V3 {
        V3 {
            one: (s.one & a.one) | (s.zero & b.one) | (a.one & b.one),
            zero: (s.one & a.zero) | (s.zero & b.zero) | (a.zero & b.zero),
        }
    }

    /// Bits where `good` and `faulty` are known and different
    pub fn differs(good: V3, faulty: V3) -> u64 {
        (good.one & faulty.zero) | (good.zero & faulty.one)
    }
}

/// Incremental three-valued fault simulator for combinational networks
pub struct XSimulator<'a> {
    aig: &'a Network,
    inputs: Vec<V3>,
    good: Vec<V3>,
    faulty: Vec<V3>,
    users: Vec<Vec<usize>>,
    outputs_of_node: Vec<Vec<usize>>,
    queued: Vec<bool>,
}

impl<'a> XSimulator<'a> {
    /// Build a simulator for a topologically sorted combinational network
    pub fn from_aig(aig: &'a Network) -> XSimulator<'a> {
        assert!(aig.is_comb());
        assert!(aig.is_topo_sorted());
        let n = aig.nb_nodes();
        let mut users = vec![Vec::new(); n];
        for i in 0..n {
            for s in aig.gate(i).dependencies() {
                if s.is_var() {
                    users[s.var() as usize].push(i);
                }
            }
        }
        for u in users.iter_mut() {
            u.sort();
            u.dedup();
        }
        let mut outputs_of_node = vec![Vec::new(); n];
        for o in 0..aig.nb_outputs() {
            let s = aig.output(o);
            if s.is_var() {
                outputs_of_node[s.var() as usize].push(o);
            }
        }
        XSimulator {
            aig,
            inputs: vec![V3::X; aig.nb_inputs()],
            good: vec![V3::X; n],
            faulty: vec![V3::X; n],
            users,
            outputs_of_node,
            queued: vec![false; n],
        }
    }

    fn sig(&self, vals: &[V3], s: Signal) -> V3 {
        let v = if s.is_constant() {
            V3::ZERO
        } else if s.is_input() {
            self.inputs[s.input() as usize]
        } else {
            vals[s.var() as usize]
        };
        if s.is_inverted() {
            v.not()
        } else {
            v
        }
    }

    /// Evaluate gate `i` on `vals`, optionally with one input stuck at a value
    fn eval(&self, vals: &[V3], i: usize, stuck: Option<(usize, bool)>) -> V3 {
        let get = |k: usize, s: &Signal| -> V3 {
            match stuck {
                Some((sk, sv)) if sk == k => V3::from_bool(sv),
                _ => self.sig(vals, *s),
            }
        };
        match self.aig.gate(i) {
            Gate::Binary([a, b], tp) => {
                let (va, vb) = (get(0, a), get(1, b));
                match tp {
                    BinaryType::And => va.and(vb),
                    BinaryType::Xor => va.xor(vb),
                }
            }
            Gate::Ternary([a, b, c], tp) => {
                let (va, vb, vc) = (get(0, a), get(1, b), get(2, c));
                match tp {
                    TernaryType::And => va.and(vb).and(vc),
                    TernaryType::Xor => va.xor(vb).xor(vc),
                    TernaryType::Maj => V3::maj(va, vb, vc),
                    TernaryType::Mux => V3::mux(va, vb, vc),
                }
            }
            Gate::Nary(v, tp) => {
                let ins = v.iter().enumerate().map(|(k, s)| get(k, s));
                match tp {
                    NaryType::And => ins.fold(V3::ONE, V3::and),
                    NaryType::Or => ins.fold(V3::ZERO, V3::or),
                    NaryType::Nand => ins.fold(V3::ONE, V3::and).not(),
                    NaryType::Nor => ins.fold(V3::ZERO, V3::or).not(),
                    NaryType::Xor => ins.fold(V3::ZERO, V3::xor),
                    NaryType::Xnor => ins.fold(V3::ZERO, V3::xor).not(),
                }
            }
            Gate::Buf(s) => get(0, s),
            Gate::Dff(_) | Gate::Lut(_) => {
                panic!("X-aware simulation supports combinational networks without LUTs")
            }
        }
    }

    /// Simulate the fault-free circuit for 64 patterns; inputs in `x` stay unknown
    pub fn run_initial(&mut self, pattern: &[u64], x: &[bool]) {
        assert_eq!(pattern.len(), self.aig.nb_inputs());
        for i in 0..pattern.len() {
            self.inputs[i] = if x[i] {
                V3::X
            } else {
                V3::from_word(pattern[i])
            };
        }
        for i in 0..self.aig.nb_nodes() {
            self.good[i] = self.eval(&self.good, i, None);
        }
        self.faulty.copy_from_slice(&self.good);
    }

    fn output_diff(&self, node: usize) -> u64 {
        let mut det = 0;
        for o in &self.outputs_of_node[node] {
            let s = self.aig.output(*o);
            det |= V3::differs(self.sig(&self.good, s), self.sig(&self.faulty, s));
        }
        det
    }

    /// Bitmask of the current patterns that detect the fault
    pub fn detects_fault(&mut self, fault: Fault) -> u64 {
        let (start, value) = match fault {
            Fault::OutputStuckAtFault { gate, value } => (gate, V3::from_bool(value)),
            Fault::InputStuckAtFault { gate, input, value } => {
                (gate, self.eval(&self.good, gate, Some((input, value))))
            }
        };
        if value == self.good[start] {
            return 0;
        }
        let mut touched = vec![start];
        self.faulty[start] = value;
        let mut det = self.output_diff(start);
        let mut heap = BinaryHeap::new();
        for u in &self.users[start] {
            self.queued[*u] = true;
            heap.push(Reverse(*u));
        }
        while let Some(Reverse(i)) = heap.pop() {
            self.queued[i] = false;
            let v = self.eval(&self.faulty, i, None);
            if v == self.good[i] {
                continue;
            }
            self.faulty[i] = v;
            touched.push(i);
            det |= self.output_diff(i);
            for u in &self.users[i] {
                if !self.queued[*u] {
                    self.queued[*u] = true;
                    heap.push(Reverse(*u));
                }
            }
        }
        for t in touched {
            self.faulty[t] = self.good[t];
        }
        det
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_x_masks_detection() {
        // z = OR(AND(a, b), x) with x unknown: AND output faults are masked when it is 0
        let mut aig = Network::default();
        let a = aig.add_input();
        let b = aig.add_input();
        let x = aig.add_input();
        let g = aig.and(a, b);
        let z = aig.add(Gate::Nary(Box::new([g, x]), NaryType::Or));
        aig.add_output(z);
        let mut sim = XSimulator::from_aig(&aig);
        // pattern bit 0: a=b=1 ; bit 1: a=0,b=1
        sim.run_initial(&[0b01, 0b11, 0], &[false, false, true]);
        let sa0 = Fault::OutputStuckAtFault {
            gate: 0,
            value: false,
        };
        let sa1 = Fault::OutputStuckAtFault {
            gate: 0,
            value: true,
        };
        // OR(1, X) = 1 but OR(0, X) = X: not detected; OR(0, X) = X: s-a-1 not detected
        assert_eq!(sim.detects_fault(sa0) & 0b11, 0);
        assert_eq!(sim.detects_fault(sa1) & 0b11, 0);
        // with x known as 0, both become detectable
        sim.run_initial(&[0b01, 0b11, 0], &[false, false, false]);
        assert_eq!(sim.detects_fault(sa0) & 0b11, 0b01);
        assert_eq!(sim.detects_fault(sa1) & 0b11, 0b10);
    }
}
