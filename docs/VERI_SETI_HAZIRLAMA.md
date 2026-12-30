# Kendi veri setinizi hazırlama

| Doküman kodu | SUM-EK1 |
|---|---|
| Revizyon | A |
| Tarih | 2026-12-30 |
| Ürün sürümü | 0.2.0 |
| Durum | Taslak, onaylanmadı |
| Hazırlayan | Ürün geliştirme ekibi |
| Onaylayan | |

Bu belge, kendi geometrilerinizin çözücü sonuçlarından model eğitiminde kullanılabilecek bir veri seti dosyası
hazırlamayı anlatır. Biçimin tam tanımı: [contracts/surrogate_dataset.md](contracts/surrogate_dataset.md) (İngilizce).

## 1. Neyle ne yapabilirsiniz

| Sayfa | Kendi veri setinizle |
|---|---|
| **Veri ve eğitim > Veri seti** | tasarımları listeler, sonuç olarak açar, eğitilmiş modelin tahminiyle karşılaştırır |
| **Veri ve eğitim > Model eğitimi** | model eğitir ve test tasarımlarında değerlendirir |
| **Tasarım**, **Optimizasyon** | **kullanılamaz**: bu sayfalar yalnız ürünle gelen parametrik aileleri (uçak, gemi, İHA) tanır |

## 2. Kurallar

- Tek bir dosya (ya da aynı kurallara uyan birkaç dosya), uzantısı **`.h5`**. Uygulama `.hdf5` uzantılı dosyaları veri
  seti olarak listelemez.
- Dosyadaki bütün tasarımlar **aynı frekans listesini**, aynı gelme açılarını ve aynı polarizasyonları kullanır.
- Her tasarım kapalı ya da açık bir PEC yüzeyin üçgen ağıdır. Tasarımların ağları farklı olabilir.
- Akım katsayıları (RWG) ve kenar tanımları **bu ürünün çözücüsünün düzeninde** olmalıdır. Başka bir çözücünün
  akımları doğrudan kullanılamaz: temel fonksiyonun yönü ve ölçeği ([CONVENTIONS.md](CONVENTIONS.md)) aynı olmalıdır.
  En güvenli yol, tasarımlarınızı bu ürünün çözücüsüyle çözmektir.
- Her tasarıma bir bölüm verin: `train` (eğitim), `val` (doğrulama), `test`, `ood` (eğitim bölgesinin dışı). `test`
  tasarımları eğitimde kullanılmaz; doğruluk onlarla ölçülür. `val` yoksa eğitim, `train` tasarımlarının bir kısmını
  doğrulamaya ayırır.
- Parametreler: her tasarımı tanımlayan birkaç sayı (ör. boy, açıklık). Sayıları ve sırası bütün tasarımlarda aynıdır.
- Model bir aileyi öğrenir: birbirine benzeyen, parametreleri değişen tasarımlar. Birkaç tasarımdan anlamlı bir model
  beklemeyin; gereken sayı ailenin genişliğine bağlıdır ve doğruluk tablosundan izlenir.

## 3. Çözücü sonuçlarını üretmek

Her tasarım ve her frekans için **monostatik** bir çözüm yapın ve sonuç dosyasında kenar tanımları ile akım
katsayılarını isteyin:

```json
"outputs": {"save_rwg": true, "save_coefficients": true}
```

Bu iki ayar web arayüzünden birlikte verilemez; çözümü uygulamanın API'siyle (`POST /api/jobs`, `config.outputs`) ya da
`rka_solve job.json` ile başlatın ([contracts/solver_cli.md](contracts/solver_cli.md)). API örneği:

```bash
curl -s -X POST http://127.0.0.1:8000/api/jobs -H "Authorization: Bearer $(cat ~/rka-data/access_key)" \
  -H "Content-Type: application/json" -d '{
  "geometry_id": "GEOMETRI_KIMLIGI",
  "config": {"frequency_hz": 300e6,
             "excitation": {"mode": "monostatic", "theta_deg": {"start": 0, "stop": 180, "step": 5},
                            "phi_deg": 0, "polarizations": ["theta", "phi"]},
             "outputs": {"save_rwg": true, "save_coefficients": true}}}'
```

Geometri kimliği geometriyi yükleyince (`POST /api/geometries/upload`) ya da `GET /api/geometries` yanıtında görünür.
Biten işin **Özet** bölümündeki **HDF5 indir** ile `result.h5` dosyasını alın.

## 4. Sonuçlardan veri seti dosyası

Aşağıdaki programı `veri_seti_yap.py` adıyla kaydedin. `h5py` ve `numpy` gerekir (ürün konteynerinde kuruludur).

Girdi bir CSV dosyasıdır; her satır bir tasarımın bir frekanstaki sonucudur. İlk üç sütundan sonraki sütunlar
parametrelerdir:

```csv
tasarim,bolum,dosya,yaricap
kure_a,train,sonuclar/kure_a_300.h5,0.45
kure_a,train,sonuclar/kure_a_350.h5,0.45
kure_b,test,sonuclar/kure_b_300.h5,0.50
kure_b,test,sonuclar/kure_b_350.h5,0.50
```

```python
# veri_seti_yap.py: rka_solve sonuç dosyalarından "rka-surrogate" veri seti
import csv, sys, time
from pathlib import Path
import h5py, numpy as np

RWG = ("edge_v0", "edge_v1", "tri_plus", "tri_minus", "vert_plus", "vert_minus")


def read(path):
    with h5py.File(path, "r") as f:
        meta = dict(f["meta"].attrs)
        mode = meta["mode"].decode() if isinstance(meta["mode"], bytes) else meta["mode"]
        if mode != "monostatic":
            sys.exit(f"{path}: monostatik değil")
        if "currents/coefficients_re" not in f or "mesh/rwg" not in f:
            sys.exit(f"{path}: save_rwg ve save_coefficients ile çözülmemiş")
        return {
            "f": float(meta["frequency_hz"]), "n": int(meta["n_unknowns"]), "method": meta["method"],
            "seconds": float(meta["solve_seconds"]),
            "v": f["mesh/vertices"][()], "t": f["mesh/triangles"][()], "rwg": {k: f["mesh/rwg/" + k][()] for k in RWG},
            "theta": f["excitations/theta_deg"][()], "phi": f["excitations/phi_deg"][()],
            "pols": [p.decode() if isinstance(p, bytes) else p for p in f["excitations/polarizations"][()]],
            "sigma": f["rcs/sigma_m2"][()], "F": f["rcs/far_field_re"][()] + 1j * f["rcs/far_field_im"][()],
            "its": f["convergence/iterations"][()],
            "cidx": f["currents/coefficient_excitation_index"][()],
            "coef": f["currents/coefficients_re"][()] + 1j * f["currents/coefficients_im"][()],
        }


def main(listing, out):
    with open(listing, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    names = list(rows[0])[3:]
    designs = {}
    for r in rows:
        d = designs.setdefault(r["tasarim"], {"split": r["bolum"], "params": [float(r[n]) for n in names], "res": []})
        d["res"].append(read(Path(listing).parent / r["dosya"]))
    for d in designs.values():
        d["res"].sort(key=lambda x: x["f"])
    first = next(iter(designs.values()))["res"][0]
    freqs = [x["f"] for x in next(iter(designs.values()))["res"]]
    params = np.array([d["params"] for d in designs.values()])
    with h5py.File(out, "w") as f:
        a = f.attrs
        a["format"], a["format_version"], a["family"] = "rka-surrogate", 1, Path(out).stem
        a["param_names"] = np.array(names, dtype="S")
        a["param_lo"], a["param_hi"] = params.min(0), params.max(0)
        a["frequencies_hz"], a["theta_deg"], a["phi_deg"] = np.array(freqs), first["theta"], first["phi"]
        a["polarizations"] = np.array(first["pols"], dtype="S")
        a["generator_version"] = "veri_seti_yap"
        a["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        for name, d in designs.items():
            res = d["res"]
            if [x["f"] for x in res] != freqs:
                sys.exit(f"{name}: frekans listesi diğer tasarımlardan farklı")
            for x in res:
                for k in ("theta", "phi", "cidx", "t"):
                    if not np.array_equal(x[k], first[k] if k in ("theta", "phi") else res[0][k]):
                        sys.exit(f"{name}: açılar, ağ ya da uyarım listesi tutarsız ({k})")
                if x["pols"] != first["pols"] or x["n"] != res[0]["n"]:
                    sys.exit(f"{name}: polarizasyonlar ya da ağ tutarsız")
            g = f.create_group("designs/" + name)
            g.attrs["params"], g.attrs["split"] = d["params"], d["split"]
            g.attrs["n_unknowns"], g.attrs["solver_method"] = res[0]["n"], res[0]["method"]
            g.attrs["solve_seconds"] = [x["seconds"] for x in res]
            g.create_dataset("vertices", data=res[0]["v"].astype(np.float32))
            g.create_dataset("triangles", data=res[0]["t"].astype(np.int32))
            for k in RWG:
                g.create_dataset("rwg/" + k, data=res[0]["rwg"][k].astype(np.int32))
            sigma = np.stack([x["sigma"] for x in res]).astype(np.float32)          # (Nf, Na, Np, 2)
            F = np.stack([x["F"] for x in res])
            g.create_dataset("sigma_m2", data=sigma)
            g.create_dataset("far_field_re", data=F.real.astype(np.float32))
            g.create_dataset("far_field_im", data=F.imag.astype(np.float32))
            g.create_dataset("label_mask", data=np.ones((len(res), sigma.shape[1] * sigma.shape[2]), np.uint8))
            g.create_dataset("n_iterations", data=np.stack([x["its"] for x in res]).astype(np.int32))
            g.create_dataset("coeff_exc_index", data=res[0]["cidx"].astype(np.int32))
            coef = np.stack([x["coef"] for x in res])                               # (Nf, Nc, N)
            g.create_dataset("coeff_re", data=coef.real.astype(np.float32))
            g.create_dataset("coeff_im", data=coef.imag.astype(np.float32))
            g.attrs["status"] = "ok"
    print(f"{out}: {len(designs)} tasarım, {len(freqs)} frekans, {first['theta'].size * len(first['pols'])} uyarım")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("kullanım: python veri_seti_yap.py liste.csv veri_seti.h5")
    main(sys.argv[1], sys.argv[2])
```

```bash
python3 veri_seti_yap.py liste.csv kurelerim.h5
```

## 5. Uygulamaya eklemek ve denetlemek

1. **Veri ve eğitim > Veri seti > Kaynaklar > Klasör ekle**: dosyanın bulunduğu klasörü ekleyin. Konteyner
   kurulumunda uygulama yalnız bağlanan klasörleri görür: `python3 tools/rka up --datasets /klasör` (ya da dosyayı
   veri klasörünün `datasets` alt klasörüne koyun).
2. Tabloda tasarım sayısını, bölümleri ve frekansları denetleyin. Bir tasarımı **Aç** ile sonuçlara aktarın ve RCS
   eğrisinin çözücü sonucuyla aynı olduğuna bakın.
3. **Model eğitimi > Yeni eğitim** sayfasında dosyayı seçip önce **Hızlı deneme** ile eğitimin yürüdüğünü görün, sonra
   **Önerilen** ile eğitin.

Bu yol 2026-12-30 tarihinde beş küre tasarımı ve iki frekansla denendi: dosya listelendi, bir tasarım sonuç olarak
açıldı, işlemcide 60 adımlık bir eğitim ve test değerlendirmesi tamamlandı. Bu deneme doğruluk hakkında bir şey
söylemez; yalnız biçimin okunduğunu gösterir. Kendi geometrilerinizle denenmedi.

## 6. Gizlilik

Veri seti dosyası geometrilerinizin ağını ve sonuçlarını içerir; kaynak geometri kadar gizli tutun.
