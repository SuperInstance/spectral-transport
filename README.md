# spectral-transport

**Spectral methods for transport on graphs — random walks, effective resistance, diffusion distances, and how long it takes to get from here to there.**

Pure Rust, zero dependencies. Uses the normalized Laplacian eigendecomposition to compute transport properties in O(n²) per query after a one-time spectral decomposition.

## What This Gives You

- **Mean first passage time (MFPT)** — expected steps for a random walk from node i to j
- **Effective resistance** — R_eff(i,j) as a spectral sum
- **Kirchhoff index** — total effective resistance of the graph
- **Commute time** — symmetrized first passage time: CT(i,j) = vol × R_eff(i,j)
- **Transport efficiency** — how close to the complete-graph optimum
- **Diffusion distance** — distance between nodes at time t under heat diffusion
- **Zero dependencies** — Jacobi eigenvalue decomposition built from scratch

## The Core Idea

The normalized Laplacian's eigendecomposition gives you closed-form expressions for every transport property. No simulation, no sampling — pure spectral computation.

For example, effective resistance between nodes i and j:

```
R_eff(i,j) = Σ_{k≥1} (1/λₖ) × (φₖ[i]/√dᵢ - φₖ[j]/√dⱼ)²
```

And commute time is just volume times resistance: `CT(i,j) = vol(G) × R_eff(i,j)`.

## Quick Start

```rust
use spectral_transport::SpectralTransport;

// Build from adjacency matrix
let adj = vec![
    vec![0.0, 1.0, 1.0, 1.0],
    vec![1.0, 0.0, 1.0, 1.0],
    vec![1.0, 1.0, 0.0, 1.0],
    vec![1.0, 1.0, 1.0, 0.0],
]; // K₄
let st = SpectralTransport::from_adjacency(adj);

// How long to random-walk from node 0 to 3?
let mfpt = st.mfpt(0, 3);
// K₄: H(i,j) = n-1 = 3 for all i≠j

// Effective resistance (K₄: R = 2/n = 0.5)
let r = st.effective_resistance(0, 3);

// Total effective resistance (Kirchhoff index)
let kf = st.kirchhoff_index();

// Commute time = vol × R_eff
let ct = st.commute_time(0, 3);

// Transport efficiency (1.0 = perfect, like complete graph)
let eff = st.transport_efficiency();

// Diffusion distance at time t (grows with graph distance for small t)
let d = st.diffusion_distance(0, 3, 0.5);
```

## API Reference

| Method | Returns | Description |
|--------|---------|-------------|
| `SpectralTransport::from_adjacency(adj)` | `Self` | Build and decompose |
| `.mfpt(i, j)` | `f64` | Mean first passage time |
| `.effective_resistance(i, j)` | `f64` | Effective resistance |
| `.kirchhoff_index()` | `f64` | Total effective resistance |
| `.commute_time(i, j)` | `f64` | Symmetrized passage time |
| `.transport_efficiency()` | `f64` | Normalized efficiency ∈ [0, 1] |
| `.diffusion_distance(i, j, t)` | `f64` | Heat kernel distance at time t |
| `.n()` | `usize` | Number of nodes |
| `.vol()` | `f64` | Total volume (sum of degrees) |

## How It Fits

Part of the SuperInstance spectral ecosystem:

- **[spectral-graph-core](https://github.com/SuperInstance/spectral-graph-core)** — Eigenvalues, CR, Laplacian construction
- **[spectral-control](https://github.com/SuperInstance/spectral-control)** — Who can steer the system
- **spectral-transport** — How information and random walks flow (this repo)

## Testing

```bash
cargo test
```

## Installation

```toml
[dependencies]
spectral-transport = { git = "https://github.com/SuperInstance/spectral-transport" }
```

## License

MIT

Part of the [SuperInstance](https://github.com/SuperInstance) ecosystem.
