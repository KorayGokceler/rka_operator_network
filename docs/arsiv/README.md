# Arşiv

Ürünün bugünkü davranışını anlatmayan eski plan ve araştırma notları bu klasördedir. Kod içindeki bazı açıklamalar bu
notlara başvurur; bu yüzden silinmediler.

30 Aralık 2026 sadeleştirmesinde depodan çıkarılan dosyalar **`arsiv` dalındadır**. O dal, sadeleştirme öncesi deponun
tamamını ve o güne kadarki bütün dalların geçmişini tutar.

```bash
git fetch origin arsiv
git checkout origin/arsiv -- surrogate/rka_surrogate/routing.py     # tek dosyayı geri getirir
git show origin/arsiv:ARSIV.md                                      # eski dalların listesi
```

## Notlar

| Belge | Konu |
|---|---|
| [PLAN.md](PLAN.md) | Çözücünün ilk proje planı |
| [NEURAL_OPERATOR_PLAN.md](NEURAL_OPERATOR_PLAN.md) | Tahmin modelinin ilk planı |
| [SURROGATE_RESEARCH.md](SURROGATE_RESEARCH.md) | Model mimarisi araştırması ve ölçümleri |
| [OPTIMIZATION_PLAN.md](OPTIMIZATION_PLAN.md) | Gradyanlı RKA + aerodinamik optimizasyon önerisi (uygulanmadı) |
| [gpu-efficiency.md](gpu-efficiency.md) | GPU süre ve bellek çalışması |
| [freq-hybrid.md](freq-hybrid.md) | Frekans ekseninde model + çözücü birleşimi |
| [hybrid-subspace.md](hybrid-subspace.md) | Uyarımların bir kısmını çözüp gerisini tahmin etme |
| [hybrid-warmstart.md](hybrid-warmstart.md) | Çözücüyü modelin tahminiyle başlatma |
| [physics-refine.md](physics-refine.md) | Tahmini fizik denklemiyle düzeltme |

## Depodan çıkarılanlar (`arsiv` dalında duruyor)

| Dosyalar | Neden |
|---|---|
| `surrogate/rka_surrogate/routing.py`, `freqhybrid.py`, `scaling.py`; `tools/` altında `refine_bench`, `subspace_hybrid`, `token_study`, `warmstart_bench`, `precision_check`, `zdump` | Aralık ortasındaki deneyler; üründe hiçbir şey kullanmıyordu. Sonuçları yukarıdaki notlardadır |
| `surrogate/configs/sweeps/` altında `freqgen`, `train_efficiency`, `minibench`, `uav`; `python/rka_py/datagen/minibench.py` | Aynı deneylerin ayar dosyaları |
| `notebooks/` altında `PRIME_L4_sweep`, `rka_colab`, `surrogate_train_colab`, `uav2_mesh_colab` ve üreticileri | Yerlerini uygulama ve `rka_sunum.ipynb` aldı |
| `notebooks/truba_drive`, `truba_veri_colab`; `cluster/truba/send_drive.sh`, `send_colab.sh`, `colab_receive.py` | Büyük dosyada yarıda kesilen aktarım yolları; Hugging Face yolu (`send_hf.sh`) kaldı |
| `cluster/truba/manifests/` altında `pilot_v1`, `large2_v1`, `ship1_v1`, `uav1_v1`, `make_large2.py` | Bırakılan veri üretimleri; `large_v1` (tanıtım modeli) ve `uav2_v1` (güncel İHA verisi) kaldı |
| `frontend/screenshots/`, `frontend/scripts/`, `frontend/src/api/exports.ts` | Eski arayüzün görüntüleri ve artık çalışmayan betikleri |

Birleştirilmemiş üç deneme de yalnız `arsiv` dalının geçmişindedir: tahmin güven aralığı
(`claude/optimistic-allen-f3dj2s`), RWG tabanlı çözücü başlığı (`codex/anchored-rwg`) ve çözülmüş uyarımlara koşullama
(`surrogate/conditioned-context`).
