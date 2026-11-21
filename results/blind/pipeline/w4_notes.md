
## Additional notes for this wave-4 comparison
- Tables follow the question's optimizers (Table 1, Table 2 as the question defines them); the Muon guidance above
  applies only where the question has a Muon update. Where the question assigns updates per parameter, add an
  "update" column and check each source used the question's assignment (a deviation is a scope DIFF).
- Where the question asks for exponents of extra axes (batch B, duration D, experts, granularity, rank, ...), keep
  every axis in every cell; the `engine` file writes them as monomials in its axis names (B = batch, D = tokens; the
  others by the question's names). Rewrite to the question's letters in the cells file.
- The `engine` file's eps for a non-Adam update is the ε of that update as the question defines it (e.g. Adafactor's
  ε1 added to G², Shampoo/SOAP eigenvalue ε, the normalisation ε of a Muon-type step): read the question to see which
  ε each column means, and convert units only with a written argument.
