# Microscaling Data Formats for Deep Learning (and the OCP MX v1.0 specification)
arXiv 2310.10537v3 · Bita Darvish Rouhani, Ritchie Zhao, Ankit More, Mathew Hall, Alireza Khodamoradi, Summer Deng, et al. · source: `references/papers/mx/main.tex` (tables in `tab_concrete.tex`). The specification it follows, "OCP Microscaling Formats (MX) Specification, Version 1.0" (Sep 2023), is not on arXiv: fetch https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf into `references/papers/mx/ocp_mx_v1.0.pdf` and extract its text layout-preserving (`pdftotext -layout`, or pypdf) to `ocp_mx_v1.0.txt`.

Anchor convention: `[tex:N]` = `main.tex:N`; `[tab:N]` = `tab_concrete.tex:N`; `[spec pP:N]` = page P of the specification, line N of `ocp_mx_v1.0.txt`.

## Block and value

- An MX block is one shared scale $X$ and $k$ elements $P_i$; block size, scale format and element format define it, and all elements share one format [tex:82]. Each block encodes the $k$ values $XP_i$ [tex:88].
- If $X$ is NaN every value is NaN; otherwise an element that is Inf or NaN passes through, $v_i=P_i$ [spec p9:292]; if $|XP_i|$ exceeds the largest Float32 the value is implementation-defined [tex:91-97, spec p9-10:288-303]. $X$ does not encode Inf [tex:104].

## Concrete formats

- MXFP8 (E5M2 or E4M3 elements), MXFP6, MXFP4 and MXINT8 all have block size $k=32$ and an E8M0 scale [tab:11-17, spec p10:307-321].
- E8M0 is an unsigned biased Float32 exponent: bias 127, supported exponents $-127$ to $127$, no infinities or zeros, NaN = $11111111_2$ [spec p14:495-505].
- FP8 elements follow the OCP FP8 specification: E4M3 max normal $\pm 2^8\times1.75=448$, min normal $2^{-6}$, min subnormal $2^{-9}$, no infinities; E5M2 max normal $\pm2^{15}\times1.75=57344$, min normal $2^{-14}$, min subnormal $2^{-16}$ [spec p11:360-375]. On conversion an implementation must support saturating (E4M3 and E5M2 to their max) and overflow (E4M3 to NaN, E5M2 to Inf) modes [spec p11-12:360-364,383-394].

## Conversion (what `formats.BlockScaled` and `precision.range.block_fractions` model)

- Specification section 6.3: $X$ is the largest power of two $\le\max_i|V_i|$ divided by the largest power of two representable in the element type; $P_i$ is $V_i/X$ quantized to the element type, normal numbers above the element max normal clamped to it with their sign; roundTiesToEven must be supported; other conversion algorithms may be supported [spec p15:548-566].
- Algorithm 1 of the paper implements it: $shared\_exp=\lfloor\log_2\max_i|V_i|\rfloor-emax_{elem}$, $emax_{elem}$ the exponent of the element format's largest normal; $X=2^{shared\_exp}$; $P_i=$ quantize$(V_i/X)$ clamping normal numbers [tex:117-131]. The offset maps the block max into the element's largest binade [tex:133]; clamping follows the specification and Infs / NaNs are not clamped [tex:135]; inputs that are subnormal in Float32 are set to zero, which the specification does not describe [tex:137]. The paper states conversion need not follow Algorithm 1 [tex:115].
- For tensors a principal axis carries the shared scale (typically the reduction dimension); conversion does not commute with transposition [tex:139].
- Neither source says what conversion does when $shared\_exp$ falls outside E8M0's $[-127,127]$.

## Engine notes

- The engine derives $emax_{elem}$ from the element `Format.max` in `formats.py` (`Format.emax` = $\lfloor\log_2\max\rfloor$: 8 for E4M3, 15 for E5M2), which agrees with the specification's FP8 table [spec p11:368-375].
- `block_fractions` holds for the Algorithm 1 / section 6.3 recipe (round-to-nearest-even, clamping) with $shared\_exp$ inside E8M0's range; it refuses a tensor RMS whose bulk would need a scale outside it.
