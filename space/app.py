"""XENO Studio — Gradio front-end over the portable C11 .xeno engine."""
import json, os, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gradio as gr
from xeno_arch import xeno_format as xf
from xeno_arch.hf2xeno import estimate_hf_model_xeno
from xeno_arch.verify_cert import generate_proof_receipt

MODEL = Path(os.environ.get("XENO_MODEL", "/app/models/xeno_micro.xeno"))
if not MODEL.exists():
    MODEL = Path(tempfile.gettempdir()) / "xeno_micro.xeno"
    xf.train_micro_xeno(Path(__file__).with_name("corpus.txt").read_text(), out_path=MODEL, steps=200,
                        d_model=96, n_layers=2, n_heads=4, d_ff=192, max_seq=64)
TOK = xf.ByteTokenizer()
CSS = "body,.gradio-container{background:#090A0D!important;color:#E7E9EE}.gr-button-primary,button.primary{background:#F59E0B!important;color:#090A0D!important}"


def chat(msg, hist, mode, temp, n):
    ids = TOK.encode(msg)[-48:] or [32]
    r = xf.run_cpu_inference(MODEL, ids, steps=int(n), mode=mode, temp=float(temp))
    txt = TOK.decode(r["tokens"])
    eb = r.get("exact_bucket") or {}
    badge = (f"\n\n`{mode}` · {r['tok_s']:.0f} tok/s · b6 `{r['b6_tag']}` · crc32c `{r['crc32c']}` · "
             f"det_bit_diffs={eb.get('det_bit_diffs','-')} kulisch_err={eb.get('kulisch_err','-')}")
    return txt + badge


def train(text, steps, d, mode):
    outp = Path(tempfile.mkdtemp()) / "trained.xeno"
    r = xf.train_micro_xeno(text or Path(__file__).with_name("corpus.txt").read_text(), steps=int(steps),
                            d_model=int(d), n_layers=1, n_heads=4, d_ff=int(d) * 2, max_seq=48, mode=mode,
                            out_path=outp)
    rows = [[h["step"], h["loss"]] for h in r["history"]]
    summ = f"loss {r['start_loss']} → {r['end_loss']} | ppl {r['start_ppl']} → {r['end_ppl']} | backend {r['backend']}"
    exp = r["export"]
    path = str(outp)
    return summ, rows, path, json.dumps(exp, indent=1, default=str)


def tamper(bit):
    raw = bytearray(MODEL.read_bytes())
    ok0 = xf.verify_xeno_file(MODEL)["ok"]
    pos = (int(bit) % (len(raw) - 96)) + 96
    raw[pos] ^= 1
    p = Path(tempfile.mkdtemp()) / "t.xeno"
    p.write_bytes(bytes(raw))
    v = xf.verify_xeno_file(p)
    return f"pristine ok={ok0}\nflipped 1 bit @ byte {pos}\nverify ok={v['ok']}  expected crc {v['crc32c']}  got {v['got_crc32c']}\n=> {'REJECTED ✔' if not v['ok'] else 'MISSED ✘'}"


def receipt():
    c = generate_proof_receipt(MODEL, TOK.encode("xeno"), steps=8)
    return json.dumps(c, indent=1, default=str)


def estimate(repo):
    try:
        return json.dumps(estimate_hf_model_xeno(repo.strip()), indent=1, default=str)
    except Exception as e:
        return f"error: {e}"


with gr.Blocks(css=CSS, title="XENO Studio") as demo:
    gr.Markdown("# ⚡ XENO Studio — verifiable 1.6-bit inference\nPortable C11 engine · `.xeno` v2 · CRC32C + Freivalds F61 · Kulisch BUCKET-IEEE")
    with gr.Tab("Chat & Verifiable Inference"):
        gr.ChatInterface(chat, additional_inputs=[gr.Radio(["exact-bucket", "resident"], value="exact-bucket", label="mode"),
                         gr.Slider(0, 1.5, 0, label="temperature"), gr.Slider(4, 64, 24, step=1, label="tokens")])
        rb = gr.Button("Generate Proof Receipt", variant="primary"); ro = gr.Code(language="json")
        rb.click(receipt, None, ro)
    with gr.Tab("Live Training Lab"):
        t = gr.Textbox(lines=5, label="corpus (empty = default)"); s = gr.Slider(20, 400, 120, step=10, label="steps")
        d = gr.Slider(32, 128, 64, step=32, label="d_model"); m = gr.Radio(["xeno_native", "baseline"], value="xeno_native", label="mode")
        b = gr.Button("Train → export .xeno", variant="primary"); o1 = gr.Textbox(label="summary")
        o2 = gr.LinePlot(x="step", y="loss", label="loss") if False else gr.Dataframe(headers=["step", "loss"])
        o3 = gr.File(label=".xeno"); o4 = gr.Code(language="json")
        b.click(train, [t, s, d, m], [o1, o2, o3, o4])
    with gr.Tab("Tamper Lab"):
        sl = gr.Slider(0, 100000, 1234, step=1, label="bit position seed")
        tb = gr.Button("Flip 1 bit & verify", variant="primary"); to = gr.Textbox(lines=5)
        tb.click(tamper, sl, to)
    with gr.Tab("HF → .xeno"):
        r_ = gr.Textbox("Qwen/Qwen2.5-0.5B-Instruct", label="HF repo id"); eb = gr.Button("Estimate", variant="primary"); eo = gr.Code(language="json")
        eb.click(estimate, r_, eo)
        gr.Markdown("[GitHub](https://github.com/bahira/xeno-arch) · [Pages](https://bahira.github.io/xeno-arch/) · [Models](https://huggingface.co/ichibanm)")

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860)
