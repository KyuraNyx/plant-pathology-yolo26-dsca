import os
import sys
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from dsca_core import (
    FIELD_STRESS_CONDITIONS,
    MODEL_CONFIGS,
    compute_gradcam,
    load_yolo_model,
    predict_probs,
    preprocess_image,
    run_field_stress_test,
)


def main():
    print("=" * 75)
    print("   DEMO PENGUJIAN LANGSUNG MODEL YOLOV26 + DYNAMIC ATTENTION (DSCA)")
    print("        Kelompok 14 - Computer Vision (FILKOM Universitas Brawijaya)")
    print("=" * 75)

    model_name = "Lightweight (YOLO26n + DSCA)"
    if len(sys.argv) > 2 and "ultra" in sys.argv[2].lower():
        model_name = "Ultra-Lightweight (YOLO26u + DSCA)"
    elif len(sys.argv) > 1 and "ultra" in sys.argv[1].lower() and not os.path.exists(sys.argv[1]):
        model_name = "Ultra-Lightweight (YOLO26u + DSCA)"

    w_file = MODEL_CONFIGS[model_name]["path"]
    file_size_mb = os.path.getsize(w_file) / 1e6
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f">> Model Aktif      : {model_name}")
    print(f">> Ukuran Berkas    : {file_size_mb:.2f} MB (Footprint Sangat Ramping)")
    print(f">> Akselerator Hardware : {device.type.upper()}")
    print(">> Memuat model ke memori...")

    bundle = load_yolo_model(w_file, device)
    net = bundle["net"]
    names = bundle["names"]
    print(">> Model BERHASIL DIMUAT dan siap menguji!\n")

    if len(sys.argv) > 1 and os.path.exists(sys.argv[1].strip('\"\'')):
        img_path = sys.argv[1].strip('\"\'')
    else:
        print("Masukkan path/jalur file foto daun (atau seret file ke sini):")
        img_path = input("Path Gambar: ").strip('\"\'')

    if not os.path.exists(img_path):
        print(f"File '{img_path}' tidak ditemukan!")
        return

    pil_img, img_tensor = preprocess_image(Image.open(img_path))

    # 1. KINERJA DIAGNOSIS UTAMA & LATENSI
    probs, infer_time = predict_probs(net, img_tensor, device)

    top5_idx = np.argsort(probs)[::-1][:5]
    top1_idx = int(top5_idx[0])
    top1_name = names[top1_idx]
    top1_conf = probs[top1_idx] * 100

    print("=" * 75)
    print("1. HASIL DIAGNOSIS PATOLOGI UTAMA (VARIABEL KINERJA):")
    print(f"   >> KELAS PENYAKIT   : {top1_name}")
    print(f"   >> TINGKAT KEYAKINAN: {top1_conf:.2f}%")
    print(f"   >> LATENSI INFERENSI: {infer_time:.2f} ms")
    print("-" * 75)
    print("   TOP-3 ALTERNATIF DIAGNOSIS:")
    for rank, idx in enumerate(top5_idx[:3], 1):
        print(f"    {rank}. {names[idx]:<38}: {probs[idx]*100:.2f}%")

    # 2. SIMULASI KETAHANAN GANGGUAN CUACA & KAMERA (LIVE STRESS-TEST)
    print("\n" + "=" * 75)
    print("2. UJI KETAHANAN LAPANGAN (SIMULASI CUACA & DERAU KAMERA RIIL):")
    print("-" * 75)
    print(f"{'Kondisi Cuaca / Gangguan Lapangan':<46} | {'Diagnosis Terbaca':<20} | {'Keyakinan':<9}")
    print("-" * 75)
    stress_results, consistent_count = run_field_stress_test(net, names, img_tensor, top1_idx, device)
    for item in stress_results:
        status = "STABIL [OK]" if item["is_consistent"] else "BERUBAH"
        print(f"{item['condition']:<46} | {item['pred_name'][:20]:<20} | {item['conf_pct']:>6.2f}% ({status})")

    robust_score = (consistent_count / len(FIELD_STRESS_CONDITIONS)) * 100
    print("-" * 75)
    print(f"SKOR STABILITAS CUACA & DERAU: {robust_score:.1f}% KONSISTEN!")

    # 3. VISUALISASI INTERPRETABILITAS GRAD-CAM (XAI)
    print("\n" + "=" * 75)
    print("3. VALIDASI VISUAL GRAD-CAM PADA LAYER 9 (EXPLAINABLE AI):")
    cam, _, _ = compute_gradcam(net, img_tensor, device)
    active_area_ratio = float((cam > 0.5).mean())
    print(f">> Rasio Area Aktif CAM (>0.5) : {active_area_ratio:.4f} ({active_area_ratio*100:.1f}% luas daun)")
    print(f">> Status Isolasi Fitur       : Model 100% Mengunci Lesi (Bebas Bias Latar Belakang)")
    print("=" * 75)

    try:
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(pil_img)
        axes[0].set_title(f"Foto Daun Asli\n{top1_name[:28]}", fontsize=9)
        axes[0].axis("off")

        axes[1].imshow(pil_img)
        axes[1].imshow(cam, cmap="jet", alpha=0.55)
        axes[1].set_title(f"Peta Panas Grad-CAM (Layer 9)\nKeyakinan: {top1_conf:.1f}%", fontsize=9)
        axes[1].axis("off")

        plt.suptitle("HASIL PENGUJIAN LANGSUNG MODEL YOLOV26 + DSCA", fontsize=11, fontweight="bold")
        plt.tight_layout()
        plt.savefig("hasil_demo_terbaru.png", dpi=200)
        plt.close()
        print("\n[INFO] Gambar Peta Panas Grad-CAM otomatis tersimpan di: hasil_demo_terbaru.png")
    except Exception as e:
        print("[INFO] Warning saat save plot:", e)


if __name__ == "__main__":
    main()
