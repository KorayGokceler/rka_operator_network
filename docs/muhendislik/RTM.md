# İzlenebilirlik matrisi (RTM)

| Doküman kodu | RTM |
|---|---|
| Revizyon | A |
| Ürün sürümü | 0.2.0 |
| Durum | Taslak, onaylanmadı |
| Hazırlayan | `tools/release/check_trace.py` (kendiliğinden üretilir) |
| Onaylayan | |

Elle düzenlemeyin: kaynak [requirements.csv](requirements.csv). Tarih için git geçmişine bakın. Tablodaki
durum, testin varlığını ve değerlendirmeyi gösterir; bir koşunun sonucunu değil (o, test raporundadır).

Gereksinim sayısı 59: 48 karşılandı, 6 kısmen, 5 doğrulanmadı.

## Gereksinimden koda ve teste

| Kimlik | Gereksinim | Yöntem | Kod | Test ya da kanıt | Durum |
|---|---|---|---|---|---|
| SOL-01 | PEC küre (ka yaklaşık 3, λ/10 ağ) monostatik eş polarizasyon sonucu Mie serisinden en çok 0,5 dB sapar | T | `core/mom` | `tests/integration/test_rka_solve.py::test_sphere_monostatic_vs_mie`<br>`gtest:Sphere.*` | karşılandı |
| SOL-02 | PEC küre bistatik sonucu Mie serisinden RMS 0,4 dB ve en çok 1,2 dB sapar | T | `core/mom` | `tests/integration/test_rka_solve.py::test_sphere_bistatic_vs_mie` | karşılandı |
| SOL-03 | EFIE, MFIE ve CFIE seçilebilir, otomatik seçim kapalı yüzeyde CFIE kullanır | T | `core/mom`<br>`apps/rka_solve` | `tests/integration/test_rka_solve.py::test_sphere_ka1_efie_mfie_cfie` | karşılandı |
| SOL-04 | Açık yüzey EFIE ile çözülür, levha için yan bakış sonucu fiziksel optikten en çok 1 dB sapar | T | `apps/rka_solve` | `tests/integration/test_rka_solve.py::test_plate_po_broadside`<br>`tests/integration/test_rka_solve.py::test_plate_oblique_vs_po` | karşılandı |
| SOL-05 | Yinelemeli çözüm doğrudan çözümle aynı sonucu verir | T | `core/solver` | `tests/integration/test_rka_solve.py::test_iterative_matches_direct`<br>`tests/integration/test_rka_solve.py::test_open_surface_converges_with_auto_settings`<br>`gtest:Krylov.*` | karşılandı |
| SOL-06 | Aynı ağda çok sayıda uyarım blok çözücüyle tek tek çözümle aynı sonucu verir | T | `core/solver` | `tests/integration/test_rka_solve.py::test_block_gmres_equals_single_solves`<br>`gtest:BlockGmres.*` | karşılandı |
| SOL-07 | MLFMA sonucu aynı ağda yoğun MoM ve Mie ile uyuşur | T | `core/mlfma` | `tests/integration/test_rka_solve.py::test_mlfma_vs_dense_and_mie`<br>`gtest:Matvec.*` | karşılandı |
| SOL-08 | Yaklaşık 1 milyon bilinmeyenli PEC küre 12 GB bellek altında çözülür | A | `core/mlfma` | `core/mlfma/README.md` | kısmen |
| SOL-09 | Geçersiz girdi bir ileti ve çıkış koduyla reddedilir | T | `apps/rka_solve` | `tests/integration/test_rka_solve.py::test_invalid_config`<br>`tests/integration/test_rka_solve.py::test_malformed_json_and_missing_config`<br>`tests/integration/test_rka_solve.py::test_garbage_mesh`<br>`tests/integration/test_rka_solve.py::test_unsupported_combinations` | karşılandı |
| SOL-10 | İptal edilen çözüm yarım sonuç dosyası bırakmaz | T | `apps/rka_solve` | `tests/integration/test_rka_solve.py::test_signal_cancellation`<br>`tests/integration/test_rka_solve.py::test_sigterm_during_setup`<br>`tests/integration/test_rka_solve.py::test_mlfma_sigterm_cancellation` | karşılandı |
| SOL-11 | Çözücü ilerlemeyi satır başına bir JSON olayıyla bildirir | T | `apps/rka_solve`<br>`core/io` | `tests/integration/test_rka_solve.py::test_event_stream`<br>`gtest:Events.*` | karşılandı |
| SOL-12 | Sonuç dosyası sözleşmedeki HDF5 yapısındadır | T | `core/io` | `gtest:ResultWriter.*`<br>`python/tests/test_io_results.py::test_contract_layout` | karşılandı |
| SOL-13 | Açı ve uyarım sıralaması sözleşmedeki gibidir | T | `core/io` | `tests/integration/test_rka_solve.py::test_angle_ordering_and_outputs`<br>`gtest:Angles.*` | karşılandı |
| SOL-14 | Kenar (RWG) tanımları ve akım katsayıları istenince üçgen ağla tutarlı yazılır | T | `core/io` | `tests/integration/test_rka_solve.py::test_save_rwg_consistent_with_triangles`<br>`tests/integration/test_rka_solve.py::test_save_coefficients_subsets` | karşılandı |
| GEO-01 | MSH, STL ve OBJ üçgen ağları okunur | T | `core/geometry`<br>`python/rka_py/geometry/mesh_io.py` | `gtest:Io.*`<br>`python/tests/test_geometry_io.py` | karşılandı |
| GEO-02 | STEP ve IGES dosyaları okunur, onarılır, metreye çevrilir ve ağlanır | T | `python/rka_py/geometry/cad.py` | `python/tests/test_geometry_cad.py::test_step_box_is_converted_to_metres`<br>`python/tests/test_geometry_cad.py::test_repair_fills_small_hole`<br>`python/tests/test_geometry_cad.py::test_iges_box_extension_variants` | karşılandı |
| GEO-03 | Kapalı olmayan yüzey bildirilir ve CFIE yerine EFIE seçilir | T | `python/rka_py/geometry`<br>`apps/rka_solve` | `python/tests/test_geometry_cad.py::test_open_surface_reports_efie_warning` | karşılandı |
| GEO-04 | Hazır şekiller (küre, levha, küp, silindir, ogive, çift ogive, badem, koni-küre) üretilir | T | `python/rka_py/geometry/shapes.py` | `python/tests/test_geometry_shapes.py::test_generate_every_shape` | karşılandı |
| GEO-05 | Seçilen frekans için ağ yeterliliği, bilinmeyen sayısı ve bellek tahmini gösterilir | T | `python/rka_py/geometry/estimate.py` | `python/tests/test_geometry_stats.py::test_estimate_small_and_large` | karşılandı |
| GEO-06 | CAD işleme arka planda yürür, arayüz beklemez ve yarım kalan iş yeniden açılışta işaretlenir | T | `backend/app/geometry_service.py` | `backend/tests/test_geometry_async.py::test_cad_upload_returns_processing_then_ready`<br>`backend/tests/test_geometry_async.py::test_restart_recovery_of_processing_geometries` | karşılandı |
| JOB-01 | İşler kuyruğa alınır ve sırayla çalışır | T | `backend/app/jobs.py` | `backend/tests/test_api.py::test_queue_serialises_jobs` | karşılandı |
| JOB-02 | Çalışan iş kullanıcı tarafından iptal edilebilir | T | `backend/app/jobs.py` | `backend/tests/test_api.py::test_cancel_running_job` | karşılandı |
| JOB-03 | Sunucu beklenmedik kapanırsa süren çözüm yeniden bulunur | T | `backend/app/jobs.py`<br>`backend/app/targets` | `backend/tests/test_targets_local.py::test_running_job_is_found_again_after_a_crash` | karşılandı |
| JOB-04 | Çözücü programı yoksa uygulama açılır, çözüm başlatılamaz ve yerine başka sonuç üretilmez | T | `backend/app/settings.py` | `backend/tests/test_solver_choice.py::test_without_a_solver_the_ui_opens_and_a_solve_fails` | karşılandı |
| JOB-05 | Çözüm SSH ile tanımlı başka bir makinede çalıştırılabilir | T | `backend/app/targets` | `backend/tests/test_targets_ssh.py::test_solve_over_ssh` | kısmen |
| RES-01 | RCS eğrisi Kartezyen ya da kutupsal çizilir, küre için Mie referansıyla karşılaştırılır ve CSV ya da PNG olarak alınır | T | `frontend/src/pages`<br>`backend/app/routers/exports.py` | `frontend/src/lib/rcs.test.ts`<br>`backend/tests/test_api.py::test_reference_endpoints`<br>`backend/tests/test_exports.py::test_png_export_names_and_errors` | karşılandı |
| RES-02 | RCS dBsm olarak gösterilir, σpq için p alıcı q verici polarizasyonudur | T | `frontend/src/lib` | `frontend/src/lib/rcs.test.ts` | karşılandı |
| RES-03 | Aynı işin iki PDF raporu tarih dışında aynıdır | T | `backend/app/report.py`<br>`backend/app/pdf.py` | `backend/tests/test_report.py::test_same_job_gives_the_same_report_except_for_the_date` | karşılandı |
| RES-04 | PDF raporda yakınsamayan uyarım, kaba ağ ve geçerlilik aralığı dışı uyarıları ilk sayfadadır ve gizlenemez | T | `backend/app/report.py` | `backend/tests/test_report.py::test_every_warning_is_on_page_one`<br>`backend/tests/test_report.py::test_the_most_warnings_possible_still_fit_on_page_one`<br>`backend/tests/test_report.py::test_search_report` | karşılandı |
| DAT-01 | Veri seti dosyası sözleşmedeki yapıdadır ve yeniden okunabilir | T | `python/rka_py/datagen` | `python/tests/test_datagen.py::test_shard_contract_roundtrip` | karşılandı |
| DAT-02 | Aynı tasarımın birden çok dosyadaki etiketleri tanımlı kurala göre birleştirilir | T | `python/rka_py/datagen` | `python/tests/test_datagen.py::test_merge_rule_latest_round_wins_and_coeff_union` | karşılandı |
| DAT-03 | Kullanıcı bilgisayardaki klasörleri veri kaynağı olarak ekleyebilir, liste yeniden açılışta korunur | T | `backend/app/library.py` | `backend/tests/test_library.py::test_folder_added_in_the_ui_feeds_the_catalogue_and_survives_a_restart`<br>`backend/tests/test_library.py::test_bad_folders_are_refused` | karşılandı |
| DAT-04 | Google Drive dosyaları seçilerek indirilir ve bozuk indirme tutulmaz (yalnız taklit Google ile sınandı) | T | `backend/app/drive.py` | `backend/tests/test_library.py::test_drive_files_are_picked_downloaded_and_checked`<br>`backend/tests/test_library.py::test_a_damaged_download_is_not_kept` | kısmen |
| DAT-05 | Kendi geometrilerinden veri seti hazırlama yolu belgelidir | D | `backend/app/datasets.py` | `docs/VERI_SETI_HAZIRLAMA.md` | kısmen |
| ML-01 | Modelin uzak alan hesabı çözücününkiyle aynıdır | T | `surrogate/rka_surrogate/farfield.py` | `surrogate/tests/test_farfield.py` | karşılandı |
| ML-02 | Doğrulamaya ayrılan tasarımlar eğitimde kullanılmaz ve ayrım her koşuda aynıdır | T | `surrogate/rka_surrogate/data.py` | `backend/tests/test_val_fraction.py::test_design_split_rule`<br>`backend/tests/test_val_fraction.py::test_dataset_val_fraction` | karşılandı |
| ML-03 | Eğitim durdurulabilir ve kaldığı yerden sürdürülebilir | T | `backend/app/training.py` | `backend/tests/test_training.py::test_stop_then_resume` | karşılandı |
| ML-04 | Eğitim sonunda test tasarımlarında RCS ve akım hatası raporlanır | T | `backend/app/training.py`<br>`surrogate/rka_surrogate/evaluate.py` | `backend/tests/test_training.py::test_train_metrics_eval_and_model_list`<br>`surrogate/tests/test_pipeline.py::test_evaluate_reports_accuracy_and_speedup` | karşılandı |
| ML-05 | Eğitim ayarları veri setine ve donanıma göre önerilir, kullanıcının yazdığı değer korunur | T | `backend/app/autotune.py`<br>`backend/app/train_config.py` | `backend/tests/test_training.py::test_recommended_preset_fits_the_data_set_and_keeps_what_the_user_typed` | karşılandı |
| ML-06 | Model tahmini çözücü sonucuyla aynı ekranda karşılaştırılabilir | T | `backend/app/demo.py` | `backend/tests/test_demo.py::test_predict_current_difference_on_the_dataset_design`<br>`frontend/src/pages/DesignPage.test.tsx` | karşılandı |
| ML-07 | Model tahmin doğruluğu sürüm için bağımsız olarak doğrulanır | A | `surrogate/rka_surrogate` | - | doğrulanmadı |
| OPT-01 | Arama tanımlanan kısıtlara uyar | T | `backend/app/genetic.py` | `backend/tests/test_genetic.py::test_constraint_is_respected_and_active`<br>`backend/tests/test_genetic.py::test_invalid_designs_are_never_proposed` | karşılandı |
| OPT-02 | Seçilen adaylar çözücüyle doğrulanabilir | T | `backend/app/optimize.py` | `backend/tests/test_optimize.py::test_morph_family_search_and_solver_check` | karşılandı |
| OPT-03 | Aynı tohumla arama aynı sonucu verir | T | `backend/app/genetic.py` | `backend/tests/test_genetic.py::test_same_seed_same_search_and_best_never_lost` | karşılandı |
| UI-01 | Arayüz Türkçe ve İngilizce kullanılır | T | `frontend/src/i18n` | `frontend/src/i18n/i18n.test.tsx` | karşılandı |
| UI-02 | Kullanım kılavuzundaki arayüz adları uygulamadaki adlardır | I | `tools/release/check_manual.py` | `tools/release/check_manual.py` | karşılandı |
| UI-03 | Geçersiz sayı girişi alan üzerinde belirtilir, ondalık virgül kabul edilir | T | `frontend/src/components` | `frontend/src/components/ui.test.tsx` | karşılandı |
| SEC-01 | Başka bir bilgisayardan erişim anahtar ister | T | `backend/app/tunnel_auth.py` | `backend/tests/test_tunnel_auth.py::test_other_computers_need_the_token_and_get_a_usable_cookie` | karşılandı |
| SEC-02 | Sunucu anahtarsız olarak ağa açık bir adreste başlamaz | T | `backend/app/tunnel_auth.py` | `backend/tests/test_tunnel_auth.py::test_server_refuses_a_public_address_without_a_key` | karşılandı |
| SEC-03 | Uzak hedeflerle dosya alışverişinde düşmanca dosya adları zarar veremez | T | `backend/app/targets` | `backend/tests/test_targets_ssh.py::test_hostile_file_names` | karşılandı |
| DSK-01 | Masaüstü uygulaması kendi sunucusunu yalnız bu bilgisayarda ve erişim anahtarıyla çalıştırır | T | `desktop/crest_desktop` | `desktop/tests/test_local.py::test_server_in_the_application` | karşılandı |
| DSK-02 | Masaüstü uygulaması SSH ile bir sunucuya kurulup bağlanır (gerçek kiralık sunucuda denenmedi) | T | `desktop/crest_desktop/remote.py` | `desktop/tests/test_remote.py::test_whole_connection` | kısmen |
| DSK-03 | Windows kurucusu gerçek bir Windows bilgisayarda kurulur ve çalışır | D | `desktop/packaging` | `ci:desktop.yml#Install, open, look` | doğrulanmadı |
| OPS-01 | Bilgisayar denetlenir, uygulama tek komutla başlatılır ve durdurulur | T | `tools/rka` | `tools/rka/tests/test_doctor.py`<br>`tools/rka/tests/test_run.py::test_local_start_and_stop` | karşılandı |
| OPS-02 | Konteyner internetsiz ve salt okunur çalışır | T | `Dockerfile` | `ci:platform.yml#Read-only image, unknown user id, no internet (as under Apptainer)` | kısmen |
| OPS-03 | Windows WSL2 ve Docker Desktop ile kurulum çalışır | D | `tools/rka` | - | doğrulanmadı |
| OPS-04 | NVIDIA kartıyla konteyner ve masaüstü kurulumu çalışır | D | `tools/rka`<br>`desktop/crest_desktop/components.py` | - | doğrulanmadı |
| OPS-05 | Gerçek bir kümede Apptainer ile çalışır | D | `cluster` | - | doğrulanmadı |
| OPS-06 | Ürün sürümü tek dosyada tutulur ve her bileşen aynı sürümü söyler | T | `VERSION` | `backend/tests/test_version.py` | karşılandı |

## Testten gereksinime

| Test ya da kanıt | Gereksinimler |
|---|---|
| `backend/tests/test_api.py::test_cancel_running_job` | JOB-02 |
| `backend/tests/test_api.py::test_queue_serialises_jobs` | JOB-01 |
| `backend/tests/test_api.py::test_reference_endpoints` | RES-01 |
| `backend/tests/test_demo.py::test_predict_current_difference_on_the_dataset_design` | ML-06 |
| `backend/tests/test_exports.py::test_png_export_names_and_errors` | RES-01 |
| `backend/tests/test_genetic.py::test_constraint_is_respected_and_active` | OPT-01 |
| `backend/tests/test_genetic.py::test_invalid_designs_are_never_proposed` | OPT-01 |
| `backend/tests/test_genetic.py::test_same_seed_same_search_and_best_never_lost` | OPT-03 |
| `backend/tests/test_geometry_async.py::test_cad_upload_returns_processing_then_ready` | GEO-06 |
| `backend/tests/test_geometry_async.py::test_restart_recovery_of_processing_geometries` | GEO-06 |
| `backend/tests/test_library.py::test_a_damaged_download_is_not_kept` | DAT-04 |
| `backend/tests/test_library.py::test_bad_folders_are_refused` | DAT-03 |
| `backend/tests/test_library.py::test_drive_files_are_picked_downloaded_and_checked` | DAT-04 |
| `backend/tests/test_library.py::test_folder_added_in_the_ui_feeds_the_catalogue_and_survives_a_restart` | DAT-03 |
| `backend/tests/test_optimize.py::test_morph_family_search_and_solver_check` | OPT-02 |
| `backend/tests/test_report.py::test_every_warning_is_on_page_one` | RES-04 |
| `backend/tests/test_report.py::test_same_job_gives_the_same_report_except_for_the_date` | RES-03 |
| `backend/tests/test_report.py::test_search_report` | RES-04 |
| `backend/tests/test_report.py::test_the_most_warnings_possible_still_fit_on_page_one` | RES-04 |
| `backend/tests/test_solver_choice.py::test_without_a_solver_the_ui_opens_and_a_solve_fails` | JOB-04 |
| `backend/tests/test_targets_local.py::test_running_job_is_found_again_after_a_crash` | JOB-03 |
| `backend/tests/test_targets_ssh.py::test_hostile_file_names` | SEC-03 |
| `backend/tests/test_targets_ssh.py::test_solve_over_ssh` | JOB-05 |
| `backend/tests/test_training.py::test_recommended_preset_fits_the_data_set_and_keeps_what_the_user_typed` | ML-05 |
| `backend/tests/test_training.py::test_stop_then_resume` | ML-03 |
| `backend/tests/test_training.py::test_train_metrics_eval_and_model_list` | ML-04 |
| `backend/tests/test_tunnel_auth.py::test_other_computers_need_the_token_and_get_a_usable_cookie` | SEC-01 |
| `backend/tests/test_tunnel_auth.py::test_server_refuses_a_public_address_without_a_key` | SEC-02 |
| `backend/tests/test_val_fraction.py::test_dataset_val_fraction` | ML-02 |
| `backend/tests/test_val_fraction.py::test_design_split_rule` | ML-02 |
| `backend/tests/test_version.py` | OPS-06 |
| `ci:desktop.yml#Install, open, look` | DSK-03 |
| `ci:platform.yml#Read-only image, unknown user id, no internet (as under Apptainer)` | OPS-02 |
| `core/mlfma/README.md` | SOL-08 |
| `desktop/tests/test_local.py::test_server_in_the_application` | DSK-01 |
| `desktop/tests/test_remote.py::test_whole_connection` | DSK-02 |
| `docs/VERI_SETI_HAZIRLAMA.md` | DAT-05 |
| `frontend/src/components/ui.test.tsx` | UI-03 |
| `frontend/src/i18n/i18n.test.tsx` | UI-01 |
| `frontend/src/lib/rcs.test.ts` | RES-01, RES-02 |
| `frontend/src/pages/DesignPage.test.tsx` | ML-06 |
| `gtest:Angles.*` | SOL-13 |
| `gtest:BlockGmres.*` | SOL-06 |
| `gtest:Events.*` | SOL-11 |
| `gtest:Io.*` | GEO-01 |
| `gtest:Krylov.*` | SOL-05 |
| `gtest:Matvec.*` | SOL-07 |
| `gtest:ResultWriter.*` | SOL-12 |
| `gtest:Sphere.*` | SOL-01 |
| `python/tests/test_datagen.py::test_merge_rule_latest_round_wins_and_coeff_union` | DAT-02 |
| `python/tests/test_datagen.py::test_shard_contract_roundtrip` | DAT-01 |
| `python/tests/test_geometry_cad.py::test_iges_box_extension_variants` | GEO-02 |
| `python/tests/test_geometry_cad.py::test_open_surface_reports_efie_warning` | GEO-03 |
| `python/tests/test_geometry_cad.py::test_repair_fills_small_hole` | GEO-02 |
| `python/tests/test_geometry_cad.py::test_step_box_is_converted_to_metres` | GEO-02 |
| `python/tests/test_geometry_io.py` | GEO-01 |
| `python/tests/test_geometry_shapes.py::test_generate_every_shape` | GEO-04 |
| `python/tests/test_geometry_stats.py::test_estimate_small_and_large` | GEO-05 |
| `python/tests/test_io_results.py::test_contract_layout` | SOL-12 |
| `surrogate/tests/test_farfield.py` | ML-01 |
| `surrogate/tests/test_pipeline.py::test_evaluate_reports_accuracy_and_speedup` | ML-04 |
| `tests/integration/test_rka_solve.py::test_angle_ordering_and_outputs` | SOL-13 |
| `tests/integration/test_rka_solve.py::test_block_gmres_equals_single_solves` | SOL-06 |
| `tests/integration/test_rka_solve.py::test_event_stream` | SOL-11 |
| `tests/integration/test_rka_solve.py::test_garbage_mesh` | SOL-09 |
| `tests/integration/test_rka_solve.py::test_invalid_config` | SOL-09 |
| `tests/integration/test_rka_solve.py::test_iterative_matches_direct` | SOL-05 |
| `tests/integration/test_rka_solve.py::test_malformed_json_and_missing_config` | SOL-09 |
| `tests/integration/test_rka_solve.py::test_mlfma_sigterm_cancellation` | SOL-10 |
| `tests/integration/test_rka_solve.py::test_mlfma_vs_dense_and_mie` | SOL-07 |
| `tests/integration/test_rka_solve.py::test_open_surface_converges_with_auto_settings` | SOL-05 |
| `tests/integration/test_rka_solve.py::test_plate_oblique_vs_po` | SOL-04 |
| `tests/integration/test_rka_solve.py::test_plate_po_broadside` | SOL-04 |
| `tests/integration/test_rka_solve.py::test_save_coefficients_subsets` | SOL-14 |
| `tests/integration/test_rka_solve.py::test_save_rwg_consistent_with_triangles` | SOL-14 |
| `tests/integration/test_rka_solve.py::test_signal_cancellation` | SOL-10 |
| `tests/integration/test_rka_solve.py::test_sigterm_during_setup` | SOL-10 |
| `tests/integration/test_rka_solve.py::test_sphere_bistatic_vs_mie` | SOL-02 |
| `tests/integration/test_rka_solve.py::test_sphere_ka1_efie_mfie_cfie` | SOL-03 |
| `tests/integration/test_rka_solve.py::test_sphere_monostatic_vs_mie` | SOL-01 |
| `tests/integration/test_rka_solve.py::test_unsupported_combinations` | SOL-09 |
| `tools/release/check_manual.py` | UI-02 |
| `tools/rka/tests/test_doctor.py` | OPS-01 |
| `tools/rka/tests/test_run.py::test_local_start_and_stop` | OPS-01 |

## Gereksinime bağlı olmayan testler

Bu testler koşulur, ama henüz bir gereksinime bağlanmamıştır.

| Test dosyası ya da gtest grubu | Bağlı olmayan test sayısı |
|---|---|
| `backend/tests/test_api.py` | 24 |
| `backend/tests/test_audit.py` | 2 |
| `backend/tests/test_bf16.py` | 5 |
| `backend/tests/test_catalog.py` | 2 |
| `backend/tests/test_dataset_file.py` | 1 |
| `backend/tests/test_demo.py` | 10 |
| `backend/tests/test_demo_abupt.py` | 6 |
| `backend/tests/test_demo_domain.py` | 4 |
| `backend/tests/test_demo_domain_api.py` | 1 |
| `backend/tests/test_demo_query.py` | 2 |
| `backend/tests/test_demo_uav.py` | 19 |
| `backend/tests/test_exports.py` | 3 |
| `backend/tests/test_genetic.py` | 2 |
| `backend/tests/test_geometry_async.py` | 10 |
| `backend/tests/test_h5safe.py` | 4 |
| `backend/tests/test_import_shard.py` | 5 |
| `backend/tests/test_library.py` | 3 |
| `backend/tests/test_notebooks.py` | 2 |
| `backend/tests/test_optimize.py` | 3 |
| `backend/tests/test_optimize_verdict.py` | 4 |
| `backend/tests/test_real_solver.py` | 1 |
| `backend/tests/test_report.py` | 10 |
| `backend/tests/test_requirements.py` | 4 |
| `backend/tests/test_result_checks.py` | 10 |
| `backend/tests/test_results_bundle.py` | 2 |
| `backend/tests/test_security_docs.py` | 2 |
| `backend/tests/test_security_key.py` | 3 |
| `backend/tests/test_security_local.py` | 3 |
| `backend/tests/test_security_paths.py` | 5 |
| `backend/tests/test_security_web.py` | 14 |
| `backend/tests/test_solver_binary.py` | 7 |
| `backend/tests/test_solver_choice.py` | 1 |
| `backend/tests/test_targets_local.py` | 7 |
| `backend/tests/test_targets_ssh.py` | 23 |
| `backend/tests/test_train_config_abupt.py` | 6 |
| `backend/tests/test_train_config_linear.py` | 4 |
| `backend/tests/test_train_config_query.py` | 3 |
| `backend/tests/test_training.py` | 15 |
| `backend/tests/test_tunnel_auth.py` | 10 |
| `backend/tests/test_val_fraction.py` | 1 |
| `desktop/tests/test_remote.py` | 2 |
| `desktop/tests/test_security.py` | 4 |
| `frontend/src/api/client.test.ts` | 14 |
| `frontend/src/api/mock/mock.test.ts` | 14 |
| `frontend/src/components/CadReportPanel.test.tsx` | 1 |
| `frontend/src/components/Library.test.tsx` | 3 |
| `frontend/src/components/ReportMenu.test.tsx` | 4 |
| `frontend/src/components/ResultWarnings.test.tsx` | 3 |
| `frontend/src/components/geometryStatus.test.tsx` | 7 |
| `frontend/src/components/training/NewRunForm.test.tsx` | 2 |
| `frontend/src/lib/angles.test.ts` | 12 |
| `frontend/src/lib/cad.test.ts` | 4 |
| `frontend/src/lib/colormap.test.ts` | 6 |
| `frontend/src/lib/convergence.test.ts` | 6 |
| `frontend/src/lib/demo.test.ts` | 9 |
| `frontend/src/lib/geometry.test.ts` | 4 |
| `frontend/src/lib/jobForm.test.ts` | 6 |
| `frontend/src/lib/jobStream.test.ts` | 5 |
| `frontend/src/lib/optimize.test.ts` | 5 |
| `frontend/src/lib/places.test.ts` | 1 |
| `frontend/src/lib/rcsSeries.test.ts` | 15 |
| `frontend/src/lib/training.test.ts` | 7 |
| `frontend/src/pages/JobSetupPage.test.tsx` | 1 |
| `frontend/src/pages/OptimizePage.test.tsx` | 4 |
| `frontend/src/pages/UavDemo.test.tsx` | 9 |
| `frontend/src/store/ui.test.ts` | 3 |
| `python/tests/test_analytic_mie.py` | 15 |
| `python/tests/test_analytic_po.py` | 5 |
| `python/tests/test_analytic_validation_compare.py` | 6 |
| `python/tests/test_datagen.py` | 17 |
| `python/tests/test_datagen_check.py` | 1 |
| `python/tests/test_datagen_uav.py` | 11 |
| `python/tests/test_dataset.py` | 3 |
| `python/tests/test_geometry_cad.py` | 18 |
| `python/tests/test_geometry_shapes.py` | 7 |
| `python/tests/test_geometry_stats.py` | 5 |
| `python/tests/test_io_results.py` | 7 |
| `python/tests/test_mesh_io_limits.py` | 4 |
| `python/tests/test_morph.py` | 10 |
| `python/tests/test_notices.py` | 2 |
| `python/tests/test_send_hf.py` | 3 |
| `python/tests/test_ship.py` | 9 |
| `python/tests/test_slivers.py` | 2 |
| `python/tests/test_uav.py` | 4 |
| `python/tests/test_validation.py` | 6 |
| `surrogate/tests/test_backbones.py` | 10 |
| `surrogate/tests/test_card.py` | 4 |
| `surrogate/tests/test_checkpoint_safety.py` | 2 |
| `surrogate/tests/test_current_metrics.py` | 1 |
| `surrogate/tests/test_data.py` | 4 |
| `surrogate/tests/test_data_abupt.py` | 17 |
| `surrogate/tests/test_data_query.py` | 7 |
| `surrogate/tests/test_decoder.py` | 7 |
| `surrogate/tests/test_gpu_efficiency.py` | 13 |
| `surrogate/tests/test_gpu_forms.py` | 2 |
| `surrogate/tests/test_infer_abupt.py` | 11 |
| `surrogate/tests/test_infer_query.py` | 7 |
| `surrogate/tests/test_layers_losses.py` | 8 |
| `surrogate/tests/test_linear_head.py` | 9 |
| `surrogate/tests/test_linear_query.py` | 7 |
| `surrogate/tests/test_metrics_log.py` | 2 |
| `surrogate/tests/test_model.py` | 3 |
| `surrogate/tests/test_model_abupt.py` | 14 |
| `surrogate/tests/test_model_query.py` | 11 |
| `surrogate/tests/test_physics.py` | 3 |
| `surrogate/tests/test_pipeline.py` | 3 |
| `surrogate/tests/test_prepare_parallel.py` | 1 |
| `surrogate/tests/test_report.py` | 3 |
| `surrogate/tests/test_sweep.py` | 1 |
| `surrogate/tests/test_tokens.py` | 2 |
| `surrogate/tests/test_train.py` | 3 |
| `surrogate/tests/test_train_abupt.py` | 16 |
| `surrogate/tests/test_train_efficiency.py` | 7 |
| `surrogate/tests/test_train_query.py` | 8 |
| `tests/integration/test_bad_inputs.py` | 2 |
| `tests/integration/test_out_of_memory.py` | 2 |
| `tests/integration/test_provenance.py` | 2 |
| `tests/integration/test_rka_solve.py` | 10 |
| `tools/release/tests/test_checks.py` | 3 |
| `tools/release/tests/test_make_str.py` | 3 |
| `tools/release/tests/test_make_svd.py` | 2 |
| `tools/release/tests/test_openapi.py` | 2 |
| `tools/rka/tests/test_entry.py` | 7 |
| `tools/rka/tests/test_hardening.py` | 3 |
| `tools/rka/tests/test_host.py` | 16 |
| `tools/rka/tests/test_private.py` | 1 |
| `tools/rka/tests/test_run.py` | 16 |
| `gtest:Assembler.*` | 4 |
| `gtest:BasisQuadrature.*` | 1 |
| `gtest:Direct.*` | 1 |
| `gtest:Excitation.*` | 1 |
| `gtest:Extraction.*` | 3 |
| `gtest:FarKernel.*` | 2 |
| `gtest:Formulation.*` | 1 |
| `gtest:Generators.*` | 3 |
| `gtest:InitialGuess.*` | 5 |
| `gtest:Interpolation.*` | 1 |
| `gtest:Job.*` | 6 |
| `gtest:MieHelper.*` | 1 |
| `gtest:Mlfma.*` | 1 |
| `gtest:Octree.*` | 1 |
| `gtest:Operators.*` | 3 |
| `gtest:Performance.*` | 1 |
| `gtest:Plate.*` | 1 |
| `gtest:Precond.*` | 13 |
| `gtest:Prepare.*` | 1 |
| `gtest:Provenance.*` | 1 |
| `gtest:Rwg.*` | 1 |
| `gtest:StaticIntegrals.*` | 4 |
| `gtest:Topology.*` | 2 |
| `gtest:Translation.*` | 1 |
| `gtest:TriangleRules.*` | 2 |
| `gtest:Vec.*` | 1 |
