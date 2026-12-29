# FicarumLLM

VERY WORK IN PROGRESS AWAITING my embedding model first.

A zero-dependency, bitwise and ternary language model built from scratch in pure Rust to experiment with [`krak_net_ml`](https://crates.io/crates/krak_net_ml).

## Overview

MaleficarumLLM explores discrete, integer-only token prediction—avoiding floating-point math entirely in favor of bitwise operations (XNOR, POPCNT, bit-shifts, and bitmasks) and ternary logic.

It serves as an experimental testbed for:
* **Discrete Training & Evolution:** Testing evolutionary weight mutation and discrete gradient approaches instead of standard floating-point backpropagation.
* **Mechanical Sympathy:** Cache-friendly, data-oriented layouts built for predictable CPU execution and minimal heap overhead.
* **Pure Rust:** Built from scratch with zero external dependencies beyond `krak_net_ml`.

## Running

Build and run the project in release mode:

```bash
cd node && cargo run --release
```
#### License

<sup>
Licensed under either of <a href="LICENSE-APACHE">Apache License, Version
2.0</a> or <a href="LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this repository by you, as defined in the Apache-2.0 license, shall
be dual licensed as above, without any additional terms or conditions.
</sub>
