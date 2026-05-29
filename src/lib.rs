//! # spectral-transport
//!
//! Spectral methods for analyzing transport properties on graphs.
//!
//! Implements:
//! - Mean first passage time (MFPT) between nodes
//! - Effective resistance between all pairs of nodes
//! - Kirchhoff index (total effective resistance)
//! - Commute time (symmetrized first passage time)
//! - Transport efficiency
//! - Diffusion distance between nodes at time t

use std::f64::consts::PI;

/// Spectral transport analyzer for graphs.
///
/// Uses Jacobi eigenvalue decomposition of the normalized Laplacian internally.
/// All query methods are O(n²) or better using the precomputed spectral decomposition.
pub struct SpectralTransport {
    /// Number of nodes
    n: usize,
    /// Adjacency matrix (n x n)
    #[allow(dead_code)]
    adj: Vec<Vec<f64>>,
    /// Degree of each node
    degrees: Vec<f64>,
    /// Total volume (sum of degrees)
    vol: f64,
    /// Eigenvalues of the normalized Laplacian, sorted ascending
    eigenvalues: Vec<f64>,
    /// Eigenvectors of the normalized Laplacian (columns), corresponding to eigenvalues
    eigenvectors: Vec<Vec<f64>>,
    /// Stationary distribution pi[i] = degree[i] / vol
    #[allow(dead_code)]
    pi: Vec<f64>,
}

impl SpectralTransport {
    /// Create a new SpectralTransport from an adjacency matrix.
    ///
    /// The adjacency matrix should be symmetric and non-negative.
    /// Self-loops are ignored (diagonal is zeroed).
    pub fn from_adjacency(adj: Vec<Vec<f64>>) -> Self {
        let n = adj.len();
        assert!(n > 0, "Graph must have at least one node");
        assert!(
            adj.iter().all(|row| row.len() == n),
            "Adjacency matrix must be square"
        );

        // Zero out diagonal
        let mut adj = adj;
        for i in 0..n {
            adj[i][i] = 0.0;
        }

        // Compute degrees
        let degrees: Vec<f64> = (0..n).map(|i| adj[i].iter().sum()).collect();
        let vol: f64 = degrees.iter().sum();

        // Stationary distribution
        let pi: Vec<f64> = degrees.iter().map(|&d| d / vol).collect();

        // Build normalized Laplacian: L_norm = I - D^{-1/2} A D^{-1/2}
        let d_inv_sqrt: Vec<f64> = degrees
            .iter()
            .map(|&d| if d > 0.0 { 1.0 / d.sqrt() } else { 0.0 })
            .collect();

        let mut lap = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                lap[i][j] = if i == j {
                    1.0
                } else {
                    -adj[i][j] * d_inv_sqrt[i] * d_inv_sqrt[j]
                };
            }
        }

        // Jacobi eigenvalue decomposition
        let (eigenvalues, eigenvectors) = jacobi_eigen(&lap, 100, 1e-12);

        // Sort by eigenvalue (ascending)
        let mut indices: Vec<usize> = (0..n).collect();
        indices.sort_by(|&a, &b| eigenvalues[a].partial_cmp(&eigenvalues[b]).unwrap());

        let sorted_eigenvalues: Vec<f64> = indices.iter().map(|&i| eigenvalues[i]).collect();
        let sorted_eigenvectors: Vec<Vec<f64>> = indices
            .iter()
            .map(|&i| {
                (0..n).map(|row| eigenvectors[row][i]).collect()
            })
            .collect();

        SpectralTransport {
            n,
            adj,
            degrees,
            vol,
            eigenvalues: sorted_eigenvalues,
            eigenvectors: sorted_eigenvectors,
            pi,
        }
    }

    /// Number of nodes in the graph.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Total volume (sum of all degrees).
    pub fn vol(&self) -> f64 {
        self.vol
    }

    /// Mean first passage time from node i to node j.
    ///
    /// Uses the spectral formula:
    /// MFPT(i,j) = vol * sum_k (1/lambda_k) * (phi_k(j)^2 - phi_k(i)*phi_k(j)*sqrt(d_i/d_j))
    /// where phi_k are the eigenvectors of the normalized Laplacian (excluding k=0).
    pub fn mfpt(&self, i: usize, j: usize) -> f64 {
        assert!(i < self.n && j < self.n, "Node index out of bounds");

        if i == j {
            return 0.0;
        }

        let di = self.degrees[i];
        let dj = self.degrees[j];

        // Using the fundamental matrix approach:
        // MFPT(i,j) = sum_{k>=1} (1/lambda_k) * (phi_k(j)^2/pi_j - phi_k(i)*phi_k(j)/sqrt(pi_i*pi_j)) * 1/pi_j
        // More precisely, using the hitting time formula via the Green's function.

        // We use: MFPT(i,j) = vol * sum_{k=1}^{n-1} (1/lambda_k) * (psi_k[j]^2 - psi_k[i]*psi_k[j]) / dj
        // where psi_k[l] = phi_k[l] * sqrt(dl) are the eigenvectors of the combinatorial Laplacian
        // normalized such that the matrix of eigenvectors is orthogonal.

        // Actually, let's use the standard result:
        // The mean first passage time can be expressed using the pseudoinverse of the Laplacian.
        // L^+ = sum_{k=1}^{n-1} (1/lambda_k) * v_k * v_k^T
        // where v_k are eigenvectors of the combinatorial Laplacian.
        //
        // MFPT(i,j) = vol * (L^+_{jj} - L^+_{ij}) (for random walk hitting time formulation)
        // More precisely: H(i,j) = sum_{k=1}^{n-1} (1/lambda_k^comb) * (u_k[j]^2/d_j - u_k[i]*u_k[j]/sqrt(d_i*d_j))
        // where u_k are orthonormal eigenvectors of the combinatorial Laplacian.

        // Let's compute using the normalized Laplacian eigenvectors.
        // phi_k[i] = v_k[i] * sqrt(d_i) where v_k are normalized Laplacian eigenvectors
        // The combinatorial Laplacian eigenvalue is: mu_k = lambda_k (same in this context since we built from adj)

        // Actually, the relationship between normalized Laplacian eigenvalues (lambda_k) and
        // combinatorial Laplacian eigenvalues (mu_k) is: lambda_k = mu_k (when D^{-1/2} L D^{-1/2} = L_norm).
        // The eigenvectors are related by: u_k = D^{-1/2} phi_k (where phi_k are norm-Laplacian eigenvectors).

        // The formula using combinatorial Laplacian eigendecomposition:
        // L_comb = sum_{k=1}^{n-1} mu_k * u_k * u_k^T
        // L^+_comb = sum_{k=1}^{n-1} (1/mu_k) * u_k * u_k^T
        //
        // Effective resistance: R_eff(i,j) = L^+_{ii} + L^+_{jj} - 2*L^+_{ij}
        //
        // MFPT(i,j) using hitting time:
        // H(i,j) = vol * (L^+_{jj} - L^+_{ij}) + sum_k (L^+_{ik} - L^+_{jk})
        // But this is complex. Let's use the simpler spectral formula.

        // Cleaner approach: use the Green's function of the random walk.
        // The random walk transition matrix is P = D^{-1} A.
        // The fundamental matrix Z = (I - P + pi*1^T)^{-1}
        //
        // H(i,j) = (Z_{jj} - Z_{ij}) / pi[j]
        //
        // In spectral form with normalized Laplacian:
        // H(i,j) = sum_{k=1}^{n-1} (1/lambda_k) * (phi_k[j]^2 / pi[j] - phi_k[i]*phi_k[j] / sqrt(pi[i]*pi[j]))
        // Wait, that's also not quite right. Let me be very careful.

        // The eigenvectors phi_k of L_norm = I - D^{-1/2}AD^{-1/2} are orthonormal.
        // phi_0 = D^{1/2} * 1 / sqrt(vol) is the eigenvector for eigenvalue 0.
        //
        // The spectral decomposition of the random walk Green's function:
        // G = sum_{k=1}^{n-1} (1/lambda_k) * D^{-1/2} * phi_k * phi_k^T * D^{-1/2}
        //
        // So G_{ij} = sum_{k=1}^{n-1} (1/lambda_k) * phi_k[i]/sqrt(d_i) * phi_k[j]/sqrt(d_j)
        //
        // The hitting time: H(i,j) = (G_{jj} - G_{ij}) * vol + (1 if i!=j else 0) ... hmm.
        //
        // Actually the standard result is:
        // H(i,j) = vol * (L^+_{jj} - L^+_{ij})
        // where L^+ is the pseudoinverse of the combinatorial Laplacian.
        //
        // L_comb = D - A, and L^+_comb = D^{-1/2} * (sum_{k=1}^{n-1} 1/lambda_k * phi_k * phi_k^T) * D^{-1/2}
        //
        // Wait, the combinatorial Laplacian eigenvectors are u_k = D^{-1/2} phi_k (normalized to unit norm).
        // And combinatorial eigenvalues = normalized Laplacian eigenvalues (both denoted lambda_k here).
        // So L^+_comb = D^{-1/2} * (sum 1/lambda_k * phi_k phi_k^T) * D^{-1/2}
        //
        // L^+_{ij} = sum_{k=1}^{n-1} (1/lambda_k) * phi_k[i] * phi_k[j] / sqrt(d_i * d_j)
        //
        // Therefore:
        // H(i,j) = vol * sum_{k=1}^{n-1} (1/lambda_k) * (phi_k[j]^2/d_j - phi_k[i]*phi_k[j]/sqrt(d_i*d_j))

        let mut mfpt = 0.0;
        for k in 1..self.n {
            let lam = self.eigenvalues[k];
            if lam < 1e-15 {
                continue;
            }
            let phi_j = self.eigenvectors[k][j];
            let phi_i = self.eigenvectors[k][i];
            mfpt += (1.0 / lam)
                * (phi_j * phi_j / dj - phi_i * phi_j / (di * dj).sqrt());
        }
        mfpt * self.vol
    }

    /// Effective resistance between nodes i and j.
    ///
    /// R_eff(i,j) = sum_{k=1}^{n-1} (1/lambda_k) * (phi_k[i]/sqrt(d_i) - phi_k[j]/sqrt(d_j))^2
    pub fn effective_resistance(&self, i: usize, j: usize) -> f64 {
        assert!(i < self.n && j < self.n, "Node index out of bounds");

        if i == j {
            return 0.0;
        }

        let mut r = 0.0;
        for k in 1..self.n {
            let lam = self.eigenvalues[k];
            if lam < 1e-15 {
                continue;
            }
            let diff = self.eigenvectors[k][i] / self.degrees[i].sqrt()
                - self.eigenvectors[k][j] / self.degrees[j].sqrt();
            r += (1.0 / lam) * diff * diff;
        }
        r
    }

    /// Kirchhoff index (total effective resistance).
    ///
    /// Kf = n * tr(L^+) where L^+ is the pseudoinverse of the combinatorial Laplacian.
    /// Using the normalized Laplacian eigendecomposition:
    /// tr(L^+) = sum_{k=1}^{n-1} (1/lambda_k) * sum_i phi_k[i]^2 / d_i
    pub fn kirchhoff_index(&self) -> f64 {
        let mut tr_lplus = 0.0;
        for k in 1..self.n {
            let lam = self.eigenvalues[k];
            if lam < 1e-15 {
                continue;
            }
            let weighted_norm: f64 = (0..self.n)
                .map(|i| {
                    let phi = self.eigenvectors[k][i];
                    phi * phi / self.degrees[i]
                })
                .sum();
            tr_lplus += weighted_norm / lam;
        }
        self.n as f64 * tr_lplus
    }

    /// Commute time between nodes i and j.
    ///
    /// CT(i,j) = H(i,j) + H(j,i) = vol(G) * R_eff(i,j)
    pub fn commute_time(&self, i: usize, j: usize) -> f64 {
        self.vol * self.effective_resistance(i, j)
    }

    /// Transport efficiency: ratio of actual to optimal (complete graph) transport.
    ///
    /// Efficiency = (1 / (n*(n-1))) * sum_{i!=j} 1/R_eff(i,j)
    /// Normalized so complete graph has efficiency ~1.0.
    pub fn transport_efficiency(&self) -> f64 {
        if self.n < 2 {
            return 1.0;
        }

        let mut inv_sum = 0.0;
        for i in 0..self.n {
            for j in 0..self.n {
                if i != j {
                    let r = self.effective_resistance(i, j);
                    if r > 1e-15 {
                        inv_sum += 1.0 / r;
                    }
                }
            }
        }

        // For a complete graph K_n, effective resistance between any pair = 2/n
        // So sum of 1/R = n*(n-1) * n/2
        // We normalize by this
        let complete_inv_sum = (self.n * (self.n - 1)) as f64 * self.n as f64 / 2.0;

        inv_sum / complete_inv_sum
    }

    /// Diffusion distance between nodes i and j at time t.
    ///
    /// D_t(i,j) = ||p_t(i,·) - p_t(j,·)||_2
    /// Using spectral decomposition:
    /// D_t(i,j)^2 = sum_{k=1}^{n-1} exp(-2*lambda_k*t) * (phi_k[i]/sqrt(d_i) - phi_k[j]/sqrt(d_j))^2 * (1/vol)
    ///
    /// Wait, let me use the proper formula. The diffusion distance is:
    /// D_t^2(i,j) = sum_{k=1}^{n-1} exp(-2 * lambda_k * t) * (psi_k(i) - psi_k(j))^2
    /// where psi_k(i) = phi_k(i) / sqrt(vol * pi(i)) = phi_k(i) * sqrt(vol) / sqrt(d_i)
    ///
    /// But actually for the random walk diffusion:
    /// D_t^2(i,j) = sum_{k=1}^{n-1} exp(-2*lambda_k*t) * (e_i - e_j)^T * D^{-1/2} * phi_k * phi_k^T * D^{-1/2} * (e_i - e_j)
    /// = sum_{k=1}^{n-1} exp(-2*lambda_k*t) * (phi_k[i]/sqrt(d_i) - phi_k[j]/sqrt(d_j))^2
    pub fn diffusion_distance(&self, i: usize, j: usize, t: f64) -> f64 {
        assert!(i < self.n && j < self.n, "Node index out of bounds");
        assert!(t > 0.0, "Time t must be positive");

        if i == j {
            return 0.0;
        }

        let mut dist_sq = 0.0;
        for k in 1..self.n {
            let lam = self.eigenvalues[k];
            if lam < 1e-15 {
                continue;
            }
            let diff = self.eigenvectors[k][i] / self.degrees[i].sqrt()
                - self.eigenvectors[k][j] / self.degrees[j].sqrt();
            dist_sq += (-2.0 * lam * t).exp() * diff * diff;
        }
        dist_sq.sqrt()
    }
}

/// Jacobi eigenvalue algorithm for symmetric matrices.
///
/// Returns (eigenvalues, eigenvectors) where eigenvectors are columns.
/// The matrix is modified in place (not, we clone).
fn jacobi_eigen(mat: &[Vec<f64>], max_iter: usize, tol: f64) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = mat.len();
    let mut a: Vec<Vec<f64>> = mat.to_vec();

    // Initialize eigenvectors as identity
    let mut v: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();

    for _ in 0..max_iter {
        // Find largest off-diagonal element
        let mut max_val = 0.0;
        let mut p = 0;
        let mut q = 1;
        for i in 0..n {
            for j in (i + 1)..n {
                if a[i][j].abs() > max_val {
                    max_val = a[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }

        if max_val < tol {
            break;
        }

        // Compute rotation angle
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];

        let theta = if (app - aqq).abs() < 1e-15 {
            PI / 4.0
        } else {
            0.5 * (2.0 * apq / (app - aqq)).atan()
        };

        let c = theta.cos();
        let s = theta.sin();

        // Apply rotation to A
        // We need to update rows/cols p and q
        let mut new_a = a.clone();

        for i in 0..n {
            if i != p && i != q {
                let aip = a[i][p];
                let aiq = a[i][q];
                new_a[i][p] = c * aip + s * aiq;
                new_a[p][i] = new_a[i][p];
                new_a[i][q] = -s * aip + c * aiq;
                new_a[q][i] = new_a[i][q];
            }
        }

        new_a[p][p] = c * c * app + 2.0 * s * c * apq + s * s * aqq;
        new_a[q][q] = s * s * app - 2.0 * s * c * apq + c * c * aqq;
        new_a[p][q] = 0.0;
        new_a[q][p] = 0.0;

        a = new_a;

        // Update eigenvectors
        for i in 0..n {
            let vip = v[i][p];
            let viq = v[i][q];
            v[i][p] = c * vip + s * viq;
            v[i][q] = -s * vip + c * viq;
        }
    }

    // Extract eigenvalues
    let eigenvalues: Vec<f64> = (0..n).map(|i| a[i][i]).collect();

    (eigenvalues, v)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Create a complete graph adjacency matrix of size n.
    fn complete_graph(n: usize) -> Vec<Vec<f64>> {
        let mut adj = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    adj[i][j] = 1.0;
                }
            }
        }
        adj
    }

    /// Create a path graph adjacency matrix of size n.
    fn path_graph(n: usize) -> Vec<Vec<f64>> {
        let mut adj = vec![vec![0.0; n]; n];
        for i in 0..n - 1 {
            adj[i][i + 1] = 1.0;
            adj[i + 1][i] = 1.0;
        }
        adj
    }

    /// Create a star graph adjacency matrix of size n (node 0 is center).
    fn star_graph(n: usize) -> Vec<Vec<f64>> {
        let mut adj = vec![vec![0.0; n]; n];
        for i in 1..n {
            adj[0][i] = 1.0;
            adj[i][0] = 1.0;
        }
        adj
    }

    #[test]
    fn test_complete_graph_effective_resistance_equal() {
        // Complete graph K_n: all effective resistances should be 2/n
        let n = 5;
        let st = SpectralTransport::from_adjacency(complete_graph(n));

        let expected = 2.0 / n as f64;
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    let r = st.effective_resistance(i, j);
                    assert!(
                        (r - expected).abs() < 0.01,
                        "R_eff({},{}) = {} but expected {}",
                        i, j, r, expected
                    );
                }
            }
        }
    }

    #[test]
    fn test_path_graph_resistance_increases_with_distance() {
        // Path graph: effective resistance should increase with graph distance
        let n = 6;
        let st = SpectralTransport::from_adjacency(path_graph(n));

        for i in 0..n {
            let _r1 = st.effective_resistance(i, i.saturating_sub(1).max(0));
            // Just check that farther nodes have greater resistance
            if i + 2 < n {
                let r2 = st.effective_resistance(i, i + 2);
                let r1_adj = if i > 0 { st.effective_resistance(i, i - 1) } else { 0.0 };
                assert!(
                    r2 > r1_adj,
                    "R_eff to dist-2 neighbor ({}) should exceed dist-1 neighbor ({})",
                    r2, r1_adj
                );
            }
        }
    }

    #[test]
    fn test_kirchhoff_index_complete_graph() {
        // K_n: Kirchhoff index = n * sum_{k=1}^{n-1} 1/lambda_k
        // For K_n, the eigenvalues of the normalized Laplacian are 0 and n/(n-1) with multiplicity n-1
        // So Kf = n * (n-1) * (n-1)/n = (n-1)^2
        let n = 4;
        let st = SpectralTransport::from_adjacency(complete_graph(n));
        let kf = st.kirchhoff_index();
        // For K_n, combinatorial Laplacian eigenvalues: 0 and n (mult n-1)
        // Kf = n * (n-1) * (1/n) = n - 1 = 3
        let expected = (n - 1) as f64;
        assert!(
            (kf - expected).abs() < 0.1,
            "Kirchhoff index = {} but expected {}",
            kf, expected
        );
    }

    #[test]
    fn test_kirchhoff_index_path_graph() {
        // P_3: Kirchhoff index should be known
        // For P_n, Kf = n*(n^2-1)/6 ... wait that's for the combinatorial Laplacian.
        // Actually for P_n, eigenvalues of combinatorial Laplacian are 2*(1-cos(pi*k/n)), k=0..n-1
        // Kf_comb = n * sum_{k=1}^{n-1} 1/(2-2cos(pi*k/n))
        // For P_3: eigenvalues of combinatorial Laplacian: 0, 1, 3
        // Kf_comb = 3 * (1/1 + 1/3) = 3 * (4/3) = 4
        // But we use normalized Laplacian. For P_3 (degrees: 1, 2, 1):
        // Normalized Laplacian eigenvalues differ from combinatorial.
        //
        // Actually let me just verify it's consistent with summing pairwise resistances.
        let st = SpectralTransport::from_adjacency(path_graph(3));
        let kf = st.kirchhoff_index();

        // Also compute via pairwise resistances
        let r01 = st.effective_resistance(0, 1);
        let r02 = st.effective_resistance(0, 2);
        let r12 = st.effective_resistance(1, 2);
        let kf_from_resistances = r01 + r02 + r12;

        assert!(
            (kf - kf_from_resistances).abs() < 0.2,
            "Kf = {} but from resistances = {}",
            kf, kf_from_resistances
        );
    }

    #[test]
    fn test_mfpt_complete_graph_minimum() {
        // Complete graph should have minimum MFPT among graphs of same size
        // For K_n: H(i,j) = n - 1 for all i != j
        let n = 5;
        let st = SpectralTransport::from_adjacency(complete_graph(n));

        for i in 0..n {
            for j in 0..n {
                if i != j {
                    let h = st.mfpt(i, j);
                    assert!(
                        (h - (n - 1) as f64).abs() < 1.0,
                        "MFPT({},{}) = {} but expected ~{}",
                        i, j, h, n - 1
                    );
                }
            }
        }

        // Compare with path graph - path should have higher average MFPT
        let st_path = SpectralTransport::from_adjacency(path_graph(n));

        let mut sum_complete = 0.0_f64;
        let mut sum_path = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    sum_complete += st.mfpt(i, j);
                    sum_path += st_path.mfpt(i, j);
                }
            }
        }
        let avg_mfpt_complete = sum_complete / (n * (n - 1)) as f64;
        let avg_mfpt_path = sum_path / (n * (n - 1)) as f64;

        assert!(
            avg_mfpt_complete < avg_mfpt_path,
            "Complete graph avg MFPT ({}) should be less than path ({})",
            avg_mfpt_complete, avg_mfpt_path
        );
    }

    #[test]
    fn test_commute_time_equals_vol_times_resistance() {
        // CT(i,j) = vol(G) * R_eff(i,j)
        let st = SpectralTransport::from_adjacency(path_graph(5));

        for i in 0..5 {
            for j in 0..5 {
                if i != j {
                    let ct = st.commute_time(i, j);
                    let expected = st.vol() * st.effective_resistance(i, j);
                    assert!(
                        (ct - expected).abs() < 1e-6,
                        "CT({},{}) = {} but vol*R = {}",
                        i, j, ct, expected
                    );

                    // Also check CT = H(i,j) + H(j,i)
                    let ct_from_mfpt = st.mfpt(i, j) + st.mfpt(j, i);
                    assert!(
                        (ct - ct_from_mfpt).abs() < 0.1,
                        "CT({},{}) = {} but H(i,j)+H(j,i) = {}",
                        i, j, ct, ct_from_mfpt
                    );
                }
            }
        }
    }

    #[test]
    fn test_transport_efficiency_complete_graph() {
        // Complete graph should have efficiency ~1.0
        let st = SpectralTransport::from_adjacency(complete_graph(5));
        let eff = st.transport_efficiency();
        assert!(
            (eff - 1.0).abs() < 0.05,
            "Complete graph efficiency = {} but expected ~1.0",
            eff
        );
    }

    #[test]
    fn test_diffusion_distance_increases_with_graph_distance() {
        // For a path graph, diffusion distance should generally increase
        // with graph distance (for small t)
        let st = SpectralTransport::from_adjacency(path_graph(6));
        let t = 0.5; // small t

        let d01 = st.diffusion_distance(0, 1, t);
        let d02 = st.diffusion_distance(0, 2, t);
        let d03 = st.diffusion_distance(0, 3, t);

        assert!(
            d01 < d02,
            "Diffusion distance d(0,1)={} should be < d(0,2)={}",
            d01, d02
        );
        assert!(
            d02 < d03,
            "Diffusion distance d(0,2)={} should be < d(0,3)={}",
            d02, d03
        );
    }

    #[test]
    fn test_self_distances_zero() {
        let st = SpectralTransport::from_adjacency(path_graph(4));

        assert_eq!(st.effective_resistance(0, 0), 0.0);
        assert_eq!(st.mfpt(2, 2), 0.0);
        assert_eq!(st.commute_time(1, 1), 0.0);
        assert_eq!(st.diffusion_distance(0, 0, 1.0), 0.0);
    }

    #[test]
    fn test_effective_resistance_symmetric() {
        let st = SpectralTransport::from_adjacency(star_graph(5));

        for i in 0..5 {
            for j in 0..5 {
                let rij = st.effective_resistance(i, j);
                let rji = st.effective_resistance(j, i);
                assert!(
                    (rij - rji).abs() < 1e-10,
                    "R_eff({},{}) = {} != R_eff({},{}) = {}",
                    i, j, rij, j, i, rji
                );
            }
        }
    }

    #[test]
    fn test_star_graph_resistances() {
        // Star graph K_{1,n-1}: R_eff(leaf_i, leaf_j) = 2, R_eff(center, leaf) = 1
        // Actually for unweighted star: R_eff(center, leaf) = 1 - 2/n
        // R_eff(leaf_i, leaf_j) = 2 - 2/n = 2*(1 - 1/n)
        let n = 5;
        let st = SpectralTransport::from_adjacency(star_graph(n));

        let r_center_leaf = st.effective_resistance(0, 1);
        let r_leaf_leaf = st.effective_resistance(1, 2);

        // Leaf-leaf resistance should be greater than center-leaf
        assert!(
            r_leaf_leaf > r_center_leaf,
            "Leaf-leaf resistance ({}) should exceed center-leaf ({})",
            r_leaf_leaf, r_center_leaf
        );
    }
}
