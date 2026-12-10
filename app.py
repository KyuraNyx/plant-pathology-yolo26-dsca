import os
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from PIL import Image
import torch
import gradio as gr

from dsca_core import (
    BASE_DIR,
    FIELD_STRESS_CONDITIONS,
    MODEL_CONFIGS,
    compute_gradcam,
    generate_gradcam_overlay,
    load_yolo_model,
    predict_probs,
    preprocess_image,
    run_field_stress_test,
)

# =====================================================================
# 1. KONFIGURASI MODEL & CACHING
# =====================================================================
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
_LOADED_MODELS = {}


def get_model(model_name: str):
    """Memuat model dengan mekanisme caching memori."""
    if model_name not in _LOADED_MODELS:
        cfg = MODEL_CONFIGS[model_name]
        bundle = load_yolo_model(cfg["path"], DEVICE)
        bundle["cfg"] = cfg
        _LOADED_MODELS[model_name] = bundle
    return _LOADED_MODELS[model_name]

# =====================================================================
# 2. FUNGSI DIAGNOSIS KOMPREHENSIF (1-KLIK)
# =====================================================================
def run_comprehensive_diagnosis(input_img, selected_model_name):
    """Menjalankan diagnosis utama, Grad-CAM, dan uji ketahanan lapangan."""
    if input_img is None:
        return (
            {"Peringatan": 0.0},
            "⚠️ Silakan unggah gambar daun atau gunakan contoh yang tersedia terlebih dahulu.",
            None,
            "Rasio Fokus Lesi: -",
            pd.DataFrame(columns=["Kondisi Lingkungan / Derau Lapangan", "Diagnosis Terbaca", "Keyakinan", "Status Konsistensi"]),
            "Skor Stabilitas: -"
        )

    pil_img, img_tensor = preprocess_image(input_img)

    model_bundle = get_model(selected_model_name)
    net = model_bundle["net"]
    names = model_bundle["names"]
    cfg = model_bundle["cfg"]

    probs, infer_time_ms = predict_probs(net, img_tensor, DEVICE)

    top5_idx = np.argsort(probs)[::-1][:5]
    top1_idx = int(top5_idx[0])
    top1_name = names[top1_idx]
    top1_conf = probs[top1_idx] * 100

    predictions_dict = {names[idx]: float(probs[idx]) for idx in top5_idx}

    metrics_md = f"""
### ⚡ Metrik Kinerja Inferensi
* **Model Terpilih**: `{selected_model_name}`
* **Ukuran Berkas Bobot**: `{cfg['size_mb']} MB`
* **Latensi Inferensi**: `{infer_time_ms:.2f} ms` (Hardware: **{DEVICE.type.upper()}**)
* **Diagnosis Teratas**: **{top1_name}** ({top1_conf:.2f}%)
    """

    try:
        cam_np, _, _ = compute_gradcam(net, img_tensor, DEVICE)
        overlay_img = generate_gradcam_overlay(pil_img, cam_np, alpha=0.55)
        active_ratio = float((cam_np > 0.5).mean()) * 100
        cam_text = f"🎯 **Rasio Fokus Lesi Daun (>0.5)**: `{active_ratio:.2f}%` dari total luas daun (Bebas bias latar belakang)."
    except Exception as e:
        overlay_img = None
        cam_text = f"Gagal menghasilkan Grad-CAM: {str(e)}"

    stress_results, consistent_count = run_field_stress_test(net, names, img_tensor, top1_idx, DEVICE)
    records = [
        {
            "Kondisi Lingkungan / Derau Lapangan": item["condition"],
            "Diagnosis Terbaca": item["pred_name"],
            "Keyakinan": f"{item['conf_pct']:.2f}%",
            "Status Konsistensi": "✅ STABIL" if item["is_consistent"] else "⚠️ BERUBAH",
        }
        for item in stress_results
    ]

    total_conds = len(FIELD_STRESS_CONDITIONS)
    robust_score = (consistent_count / total_conds) * 100
    robust_df = pd.DataFrame(records)
    robust_score_text = f"🛡️ **Skor Stabilitas Lapangan**: **{robust_score:.1f}% Konsisten** ({consistent_count}/{total_conds} kondisi cuaca/derau tetap mendiagnosis kelas yang sama)."

    return predictions_dict, metrics_md, overlay_img, cam_text, robust_df, robust_score_text

# =====================================================================
# 3. FUNGSI KOMPARASI 3 MODEL SEKALIGUS
# =====================================================================
def run_compare_all_models(input_img):
    """Menjalankan inferensi ketiga model sekaligus untuk perbandingan langsung."""
    if input_img is None:
        return pd.DataFrame(columns=["Varian Model", "Diagnosis Teratas", "Keyakinan", "Latensi Inferensi", "Ukuran Berkas", "Deskripsi Keunggulan"])

    _, img_tensor = preprocess_image(input_img)

    records = []
    for model_name, cfg in MODEL_CONFIGS.items():
        m_bundle = get_model(model_name)
        probs, latency_ms = predict_probs(m_bundle["net"], img_tensor, DEVICE)

        top1_idx = int(np.argmax(probs))
        records.append({
            "Varian Model": model_name,
            "Diagnosis Teratas": m_bundle["names"][top1_idx],
            "Keyakinan": f"{probs[top1_idx] * 100:.2f}%",
            "Latensi Inferensi": f"{latency_ms:.2f} ms",
            "Ukuran Berkas": f"{cfg['size_mb']} MB",
            "Deskripsi Keunggulan": cfg["badge"]
        })

    return pd.DataFrame(records)

# =====================================================================
# 4. PERAKITAN ANTARMUKA WEB GRADIO BLOCKS
# =====================================================================

def build_app():
    custom_css = """
    .gradio-container { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
    .header-box { text-align: center; padding: 20px; background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); color: white; border-radius: 12px; margin-bottom: 20px; }
    .header-box h1 { margin: 0; font-size: 26px; font-weight: 700; color: #ffffff; }
    .header-box p { margin: 5px 0 0; opacity: 0.9; font-size: 14px; }
    """

    with gr.Blocks(title="Sistem Diagnosis Patologi Daun - YOLO26 DSCA", css=custom_css, theme=gr.themes.Soft()) as demo:
        with gr.Row():
            gr.HTML("""
            <div class="header-box">
                <h1>🌿 SISTEM DIAGNOSIS PATOLOGI DAUN BERBASIS YOLO26 + DYNAMIC ATTENTION (DSCA)</h1>
                <p>Kelompok 14 &bull; Tugas Proyek Computer Vision &bull; Fakultas Ilmu Komputer Universitas Brawijaya</p>
            </div>
            """)

        with gr.Row():
            model_selector = gr.Radio(
                choices=list(MODEL_CONFIGS.keys()),
                value="Lightweight (YOLO26n + DSCA)",
                label="⚙️ Pilih Varian Model Aktif",
                info="Lightweight (-14% param) dan Ultra-Lightweight (-65% param) memanfaatkan modul DSCA pada Layer 9."
            )

        with gr.Row():
            # KOLOM KIRI: INPUT
            with gr.Column(scale=5):
                gr.Markdown("### 📥 1. Masukan Citra Daun Tanaman")
                image_input = gr.Image(
                    sources=["upload", "webcam"],
                    type="pil",
                    label="Unggah Berkas Gambar atau Ambil Foto dari Kamera",
                    height=300
                )

                # Tombol Aksi
                with gr.Row():
                    btn_diagnose = gr.Button("🚀 DIAGNOSA KOMPREHENSIF", variant="primary", scale=2)
                    btn_compare = gr.Button("⚖️ BANDINGKAN 3 MODEL", variant="secondary", scale=1)

                # Contoh Bawaan
                example_daun1 = str(BASE_DIR / "daun 1.jpeg")
                example_daun2 = str(BASE_DIR / "daun 2.jpeg")
                preset_examples = []
                if os.path.exists(example_daun1): preset_examples.append([example_daun1])
                if os.path.exists(example_daun2): preset_examples.append([example_daun2])

                if preset_examples:
                    gr.Markdown("#### 📂 Atau Pilih Citra Contoh Bawaan:")
                    gr.Examples(
                        examples=preset_examples,
                        inputs=image_input,
                        label="Klik gambar contoh di bawah untuk langsung mencoba:"
                    )

            # KOLOM KANAN: OUTPUT UTAMA & GRAD-CAM
            with gr.Column(scale=5):
                gr.Markdown("### 🎯 2. Hasil Diagnosis & Interpretabilitas Visual")
                label_output = gr.Label(num_top_classes=3, label="Hasil Diagnosis Penyakit (Top-3)")
                metrics_output = gr.Markdown(value="*Pilih gambar dan klik tombol diagnosa untuk melihat hasil.*")
                
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### 🔍 Peta Panas Grad-CAM (Layer 9)")
                        gradcam_output = gr.Image(type="pil", label="Visualisasi Aktivasi Lesi Daun (Overlay Jet)", height=240)
                        cam_text_output = gr.Markdown(value="")

        # BAGIAN BAWAH: UJI KETAHANAN LAPANGAN (STRESS-TEST)
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 🛡️ 3. Validasi Ketahanan Lapangan (*Field Robustness Live Stress-Test*)")
                robust_score_output = gr.Markdown(value="*Simulasi gangguan cuaca & kamera riil akan diproses saat tombol diagnosa diklik.*")
                robust_table_output = gr.Dataframe(
                    headers=["Kondisi Lingkungan / Derau Lapangan", "Diagnosis Terbaca", "Keyakinan", "Status Konsistensi"],
                    datatype=["str", "str", "str", "str"],
                    label="Tabel Respon Model terhadap Simulasi Cuaca Ekstrim & Derau Sensor Kamera",
                    interactive=False
                )

        # BAGIAN BAWAH TAMBAHAN: TABEL KOMPARASI 3 MODEL
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 📊 4. Komparasi Performa Multi-Model (Baseline vs Lightweight vs Ultra-Lightweight)")
                gr.Markdown("*Klik tombol **'Bandingkan 3 Model'** di atas untuk mengevaluasi gambar yang sama ke seluruh model.*")
                compare_table_output = gr.Dataframe(
                    headers=["Varian Model", "Diagnosis Teratas", "Keyakinan", "Latensi Inferensi", "Ukuran Berkas", "Deskripsi Keunggulan"],
                    datatype=["str", "str", "str", "str", "str", "str"],
                    label="Hasil Evaluasi Lintas Model",
                    interactive=False
                )

        # EVENT HANDLERS
        btn_diagnose.click(
            fn=run_comprehensive_diagnosis,
            inputs=[image_input, model_selector],
            outputs=[label_output, metrics_output, gradcam_output, cam_text_output, robust_table_output, robust_score_output]
        )

        btn_compare.click(
            fn=run_compare_all_models,
            inputs=[image_input],
            outputs=[compare_table_output]
        )

    return demo

# =====================================================================
# 7. TITIK MASUK PROGRAM
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Web App Diagnosis Patologi Daun YOLO26 + DSCA")
    parser.add_argument("--share", action="store_true", help="Buat link publik sementara via Gradio Share")
    parser.add_argument("--port", type=int, default=7860, help="Port lokal server Gradio (default: 7860)")
    args = parser.parse_args()

    print("=" * 70)
    print("   MEMULAI SERVER WEB APP YOLOV26 + DYNAMIC ATTENTION (DSCA)")
    print("         Kelompok 14 - Computer Vision (FILKOM UB)")
    print("=" * 70)
    print(f">> Akselerator Terdeteksi : {DEVICE.type.upper()}")
    print(f">> Port Lokal Server     : http://127.0.0.1:{args.port}")
    if args.share:
        print(">> Opsi Share Aktif      : Menghasilkan link publik sementara Gradio...")
    print("=" * 70)

    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)
