# fq (vendored)

`fq` is Evan Daniel's smooth quench and polish engine for packings of unit squares: a PHR augmented
Lagrangian with a free separating line per pair, solved by L-BFGS, then an SLP polish and an exact SAT
repair. Source: github.com/evand/square-packing, `search/packer/src/{fq,ldl,lpipm}.rs`, MIT License
(see LICENSE). The three source files are unmodified copies; Cargo.toml keeps only the `fq` binary.

Reviewed before use (2026-12-28): its only side effects are reading `--in` (and an optional `--groups @file`),
writing `--out` through a temp file and rename, an optional `--dump-lp DIR`, and stdin/stdout in `serve` mode.

Build: `cargo build --release` (binary at `target/release/fq`). File format: `n s`, then `x y theta_degrees`
per square, in a box [0, s]^2.
