# Hesap hedefleri

Bir çözümün ya da eğitimin **hangi makinede** çalışacağını seçen katman. Kod: `backend/app/targets/`.

| Hedef | Çözüm | Eğitim | Durum |
|---|---|---|---|
| `local` (bu bilgisayar) | var | var | Eski davranış aynı kaldı |
| `ssh` | var | **yok** | İlk sürüm. Yalnızca taklit bir `ssh` programıyla denendi, gerçek bir sunucuda henüz denenmedi |
| Slurm, iş çeken ajan | yok | yok | Aynı arayüzün arkasına gelecek |

## Arayüz

İş birimi bir **klasördür**: çözüm için `docs/contracts/solver_cli.md`, eğitim için `training.py` başındaki liste.
Bir hedef (`base.py`, `Target`) şunları yapar:

- `probe`: donanımı sorar.
- `submit`: klasördeki işi başlatır. İş, sunucu kapansa da yaşayabilmelidir.
- `poll`: işin durumunu okur ve ilerleme dosyalarını yerel klasörde güncel tutar.
- `stop`: durdurur (`force` ile öldürür).
- `fetch`: sonucu yerel klasöre getirir.
- `attach`, `cleanup`, `close`: yeniden başlatmadan sonra işi bulma, hedefi temizleme, bekleyen çağrıları bırakma.

`jobs.py` yalnız yerel klasöre bakar; işin nerede çalıştığını bilmez. Her hedefin ayrı sırası vardır, kapalı bir sunucu
yerel işleri bekletmez.

## Sunucu yeniden başlarsa

Çözücü olaylarını `solver.out` dosyasına yazar, `run.json` işin kimliğini tutar. İş bitince ikisi de silinir.

- **Sunucu çökerse** yerel çözücü çalışmaya devam eder. Yeni sunucu işi süreç numarası ve başlama zamanıyla bulur ve
  izlemeyi sürdürür; iş arada bittiyse sonucunu alır.
- **Sunucu normal kapatılırsa** yerel çözücü de durdurulur (eskisi gibi). `RKA_KEEP_JOBS=1` bunu kapatır.
- **SSH işleri** iki durumda da hedefte çalışmaya devam eder.

## SSH hedefi tanımlamak

Dosya: `<RKA_DATA_DIR>/targets.json` ya da `RKA_TARGETS_FILE`. Değişince kendiliğinden yeniden okunur.

```json
{"targets": [{
  "id": "lab", "type": "ssh", "label": "Laboratuvar GPU", "host": "lab-gpu",
  "root": "~/rka_jobs", "solver": "~/rka/bin/rka_solve", "threads": 0, "max_jobs": 1,
  "paths": [{"local": "/data/uav", "target": "/mnt/veri/uav"}]
}]}
```

- `host`: `~/.ssh/config` içindeki takma ad ya da makine adı. İsteğe bağlı `user` ve `port` da yazılabilir.
- `solver`: yol ya da komut listesi, ör. `["apptainer", "exec", "/opt/rka.sif", "rka_solve"]`.
- `threads`: 0 ise hedefin bütün çekirdekleri. `poll_s`: durum sorma aralığı (3 s).
- `paths`: iki makinede de bulunan klasörler. Bu klasörlerdeki dosya, boyutu aynıysa kopyalanmaz.
- `max_upload_mb`: daha büyük dosya kopyalanmaz, iş hata verir (2048).

Önce terminalden `ssh lab-gpu` ile bir kez bağlanıp sunucu anahtarını onaylayın. Hedefte POSIX kabuğu, coreutils ve
çözücü yeterlidir; Python gerekmez.

**Hedefteki klasörler:** `root/jobs/<iş>/` iş bitince silinir. `root/cache/<sha256>.<uzantı>` kalır; aynı ağ dosyası
ikinci kez gönderilmez.

**Bağlantı koparsa** adım yinelenir. Gönderme ve indirme kaldığı yerden sürer, sonunda sha256 denetlenir. İş en çok bir
kez başlatılır. Başlatma 10 dakika boyunca denenir; çalışan iş ise süresiz beklenir ve iş kaydında `connection` alanı
görünür. İptal edilen işin hedefine 2 dakika ulaşılamazsa iş bırakılır ve hedefte sürüyor olabileceği yazılır.

`rsync` kullanılmıyor: kaldığı yerden devam zaten var ve hedefte ek program gerekmiyor.

## Güvenlik

- Hedefler yalnız sunucudaki dosyadan okunur; API ile hedef eklenemez ve değiştirilemez. İstek yalnız tanımlı bir `id`
  seçebilir ve yalnız bizim iş türlerimizi başlatır.
- Dosyada parola ya da anahtar alanı yoktur; bilinmeyen alan içeren tanım reddedilir. Girişi sistemdeki `ssh` ve
  `ssh-agent` yapar (`BatchMode=yes`, `StrictHostKeyChecking=yes`).
- Hedefte çalışan betikler sabittir. Ad ve yollar tırnaklanmış argüman olarak gider, betiğin içine yazılmaz.
- API makine adını, kullanıcıyı ve yolları göstermez.
- `solver` alanı bir komuttur: dosyayı yazabilen kişi hedefte komut çalıştırabilir. Dosya yalnız sunucuyu işleten kişinin
  olmalıdır.

## API

- `GET /api/targets` → `{"default": "local", "targets": [...], "errors": [...]}`. Her hedef: `id`, `kind`, `label`,
  `kinds` (`solve`, `train`), `max_jobs`, `state` (`checking`, `ready`, `unreachable`, `error`), `message`, `checked_at`,
  `hardware`, `jobs`. Durum 60 s saklanır ve arka planda yenilenir; yanıt en çok yaklaşık 1 s bekler.
- `POST /api/jobs` ve `POST /api/training/runs`: isteğe bağlı `target`, varsayılan `local`. Tanımsız hedef 422 döner.
- İş kaydında `target` ve yalnız bağlantı yokken `connection: {"state": "lost", "since", "message"}` bulunur.

## Eksikler

- **SSH ile eğitim.** Gerekenler: eğitim klasörünü göndermek, `status.json`, `metrics.jsonl`, `progress.json` ve
  `train.log` dosyalarını `poll` ile getirmek, `stop_request` yazmak, `last.ckpt` ve en iyi modeli getirmek, shard
  yollarını `place` ile çevirmek. Hedefte aynı sürüm kod ve Python ortamı gerekir; bu yüzden ortak imaj önce gelmeli.
- **Büyük veri.** 41 GB'lık dosya `paths` ile tanımlanır ya da elle kopyalanır. İçerik özeti yalnız bellekte tutulur;
  `paths` yalnız boyuta bakar.
- **Önbellek temizliği yok.** `root/cache` elle silinir (iş çalışmazken).
- Hedefe ulaşılamadığında bırakılan işlerin klasörü orada kalır.
- Her durum sorgusu yeni bir SSH bağlantısıdır. `~/.ssh/config` içinde açık bir `ControlMaster` varsa kullanılır.
- **Windows:** sunucu tarafında `SIGKILL`, `killpg`, `setsid` ve `resource` kullanılmıyor, ama bu yalnız Linux'ta taklit
  çağrılarla denendi. Windows'ta süreçler doğrudan sonlandırılır; hedef makine olarak Windows desteklenmez.
