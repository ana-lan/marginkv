// app/components/Limitations.tsx
import trace3 from "@/data/trace3.json";

export default function Limitations() {
  return (
    <section id="limitations">
      <h2>Limitations</h2>
      <ul className="lim">
        <li>One model (Qwen3-Reranker-0.6B), two BEIR datasets, one seed.</li>
        <li>
          Documents are truncated to 256 tokens and only the BM25 top 20 is reranked, so absolute scores sit below
          published full-length numbers. The storage calculator&apos;s sizes hold for any length; quality was only
          measured up to 256 tokens.
        </li>
        <li>
          Every doc-first and compression result depends on the LoRA adaptation. The doc-first LoRA misses the
          pre-registered order gate on SciFact by a small margin (CI includes zero); it is reported as is. The
          length-matched retrain changed negatives, sources and labels along with length, both of its arms got worse on
          SciFact, and the gap change was not shown, so the cause stays open. One attempt per arm.
        </li>
        <li>
          Quantization quality comes from fake quantization (quantize, dequantize, score). Quality and stored bytes
          are measured; attention speed on compressed caches is not. Keys are quantized after RoPE. The shared
          system and instruction prefix stays BF16 and is stored once.
        </li>
        <li>
          Quality was measured with each document&apos;s own copy of the shared prefix; storage assumes one shared
          copy. The score effect is several times below bf16 noise.
        </li>
        <li>
          Pruning importance comes only from the document&apos;s own attention (the query is never seen, by design),
          averaged over all heads and layers into one kept set shared across layers; learned or per-layer selection
          may do better. Random pruning uses one seed. The early-token finding is post hoc.
        </li>
        <li>
          Combined compression covers one pruning setting (uniform 75%) and two formats. Its interaction CIs are a few
          thousandths wide, so smaller compounding can&apos;t be ruled out. &quot;Smallest within one point&quot; is
          relative to the settings measured.
        </li>
        <li>
          Disk numbers come from one rented GPU&apos;s container disk and our own Python loader (two CPU copies per
          file, unfused INT4 dequant). A zero-copy or GPU-direct loader and a fused kernel would change the absolute
          numbers and possibly the INT4 vs FP8 order. Recompute was measured for this 0.6B model at about 300 tokens;
          the balance depends on model size and document length.
        </li>
        <li>
          Serving numbers come from one rented RTX 4090, vLLM {trace3.vllm_version} defaults (
          {trace3.block_size}-token blocks), one run per configuration, replaying BEIR test queries in file order
          with no arrival times. It is a benchmark, not a production deployment. High-concurrency throughput is
          noisy run to run, so settings are not ranked on it.
        </li>
        <li>
          vLLM&apos;s FP8 KV used default scales (no calibration); its score error is larger than the calibrated FP8
          in the quantization study.
        </li>
        <li>
          The query-first serving baseline is the original model; the doc-first settings use the LoRA. Each is
          compared to its own Hugging Face reference.
        </li>
        <li>
          The released weights were trained on MS MARCO, which is licensed for non-commercial research.
        </li>
      </ul>
    </section>
  );
}