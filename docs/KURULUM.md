# Kurulum: Windows, Linux, kiralık sunucu, küme

Ürünün tamamı (çözücü, sunucu, arayüz, model kodu) tek bir konteyner imajındadır. İmajı bilgisayarınızda siz
hazırlarsınız; hazır bir imaj yayımlanmıyor. Başlatma, denetleme ve durdurma işini `rka` komutu yapar.

```
python3 tools/rka doctor     # bu bilgisayar uygun mu, ne eksik?
python3 tools/rka up         # imaj yoksa hazırlar, başlatır, adresi yazar
python3 tools/rka status     # çalışıyor mu, adresi ne?
python3 tools/rka down       # durdurur; veriler kalır
```

Komut yalnız Python 3.9 ya da yenisini ister, başka paket kurmaz. Kısaca `rka` yazmak için: `pipx install ./tools/rka`
(komutu yine proje klasöründe çalıştırın).

## Ne denendi, ne denenmedi

| Yol | Durum |
|---|---|
| Linux, Docker, işlemci: imaj derleme, `rka up`, küçük bir çözüm (küre, Mie serisiyle karşılaştırma), `rka down` | denendi; PyTorch'un kurulduğu adım hariç (deneme makinesinden o adrese erişilemedi) |
| Apptainer 1.6, işlemci: aynı imajdan `.sif`, yetkisiz kullanıcıyla `rka up` ve aynı çözüm | denendi, ama tek bir deneme makinesinde; **gerçek bir kümede denenmedi** |
| NVIDIA kartı (Docker `--gpus`, Apptainer `--nv`), `rka:cuda` imajı | **denenmedi** |
| Windows 10/11 + WSL2 + Docker Desktop | **gerçek makinede denenmedi**; `rka` komutunun Windows kolları yalnız taklit edilerek sınandı |
| Kiralık GPU sunucusu, SSH tüneli | **denenmedi** |
| macOS, ARM işlemci (x86 öykünmesiyle) | **denenmedi** |
| AMD ve Apple ekran kartları | desteklenmiyor; hesap işlemcide yapılır |

## Gerekenler

- x86-64 işlemci, AVX2 ile (Intel'de 2013, AMD'de 2017 sonrası çoğu model).
- Disk: işlemci imajı için en az 10 GB, CUDA imajı için 30 GB boş yer (tahmin). Veri setleri ayrıca.
- Ekran kartı isteğe bağlıdır. Güncel CUDA imajı (CUDA 13.2) NVIDIA Turing kuşağı (RTX 20, T4) ya da yenisini ve **580 ya
  da yeni sürücü** ister. Kart uygun değilse `rka up` nedenini yazar ve işlemciyle başlatır.
- İmaj hazırlanırken internet gerekir; sonra gerekmez.

## Windows (WSL2 + Docker Desktop)

Çözücü doğrudan Windows'ta çalışmaz, konteynerde çalışır.

1. Yönetici PowerShell'de `wsl --install`, sonra bilgisayarı yeniden başlatın.
2. [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/) kurun ve açın. Büyük şirketlerde
   ücretli lisans gerekebilir; koşullarına bakın.
3. NVIDIA kartı varsa yalnız **Windows** sürücüsünü güncelleyin; WSL içine sürücü kurmayın.
4. Git ve Python kurulu olsun, sonra PowerShell'de:

```powershell
git clone <depo adresi> rka
cd rka
py tools\rka doctor
py tools\rka up --data D:\rka-data
```

Bellek az görünürse (`doctor` bunu yazar) `%UserProfile%\.wslconfig` dosyasına `[wsl2]` başlığı altında `memory=24GB`
gibi bir satır ekleyip `wsl --shutdown` çalıştırın.

Python kurmak istemezseniz: önce veri klasörünü oluşturun, sonra `docker compose up -d --build`; adres ve anahtar
`docker compose logs rka` çıktısındadır (yalnız ilk açılışta yazılır).

## Linux (NVIDIA kartıyla ya da kartsız)

1. [Docker Engine](https://docs.docker.com/engine/install/) kurun ve kendinize izin verin:
   `sudo usermod -aG docker $USER` (oturumu kapatıp açın). Bu izin yönetici yetkisine denktir.
2. NVIDIA kartı varsa 580 ya da yeni sürücüyü ve
   [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
   paketini kurun, sonra:

```bash
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
docker run --rm --gpus all ubuntu nvidia-smi        # kart burada görünmeli
```

3. Proje klasöründe:

```bash
python3 tools/rka doctor
python3 tools/rka up --data ~/rka-data --datasets /buyuk-disk/shards
```

`--datasets` klasörü yalnız okunur. `--gpu off` kartı kullanmaz, `--port 8010` başka port seçer, `--dry-run` hiçbir şey
başlatmadan komutu yazar, `--build` kod güncellenince imajı yeniden hazırlar.

`rka` komutu olmadan aynı iş (Docker'ın kendi komutlarıyla):

```bash
docker build -t rka:cuda --build-arg TORCH_VARIANT=cu132 .      # kartsız: docker build -t rka:cpu .
mkdir -p ~/rka-data
docker run -d --init --name rka --gpus all --shm-size 4g --user "$(id -u):$(id -g)" \
  -p 127.0.0.1:8000:8000 -v ~/rka-data:/data -v rka-work:/work rka:cuda
docker logs rka                                                 # adres ve anahtar
```

**Eski kartlar (P100, V100, GTX 10):** güncel CUDA imajı çalışmaz. CUDA 12.6'lı son PyTorch dalı 2.14'tür; şu derleme
denenmedi: `docker build -t rka:cuda --build-arg TORCH_VARIANT=cu126 --build-arg TORCH_VERSION=2.14.0 .` Sonra
`rka up` yerine yukarıdaki `docker run` komutunu kullanın.

## Kiralık GPU sunucusu (SSH ile)

Docker çalıştırabilen bir sunucu seçin (sanal makine ya da tam sunucu). Yalnız bir konteyner kiralayan hizmetlerde
Docker çalışmaz; bu paket onlarda şimdilik kullanılamaz.

Sunucuda:

```bash
git clone <depo adresi> rka && cd rka
python3 tools/rka doctor
python3 tools/rka up --data /kalici-disk/rka-data
```

Kendi bilgisayarınızda (PowerShell'de de aynı), açık kaldığı sürece bağlantı sürer:

```bash
ssh -N -L 8000:127.0.0.1:8000 kullanici@sunucu-adresi
```

Sonra `rka up` komutunun yazdığı `http://127.0.0.1:8000/?token=...` adresini kendi tarayıcınızda açın. Sunucuda port
açmanız gerekmez; açmayın. SSH koparsa hesap sunucuda sürer, tüneli yeniden kurmanız yeter. Sunucuyu silmeden önce veri
klasörünü indirin.

## Küme (Apptainer)

Kümede genellikle Docker yoktur. İmajı Docker olan bir bilgisayarda hazırlayıp taşıyın:

```bash
docker build -t rka:cuda --build-arg TORCH_VARIANT=cu132 .
docker save rka:cuda -o rka.tar
scp rka.tar kullanici@kume:/genis/alan/

# kümede (merkezinizin izin verdiği bir düğümde)
apptainer build rka.sif docker-archive:rka.tar
```

Slurm işi (bölüm, süre ve kart adını merkezinize göre değiştirin):

```bash
#!/bin/bash
#SBATCH --job-name=rka --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=64G --gres=gpu:1 --time=08:00:00
D=/genis/alan/rka-data
mkdir -p "$D/work"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID" APPTAINERENV_SLURM_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK"
apptainer run --nv --cleanenv --bind "$D:/data" --bind "$D/work:/work" /genis/alan/rka.sif
```

`rka up` bu iş dosyasında kullanılmaz: sunucuyu arka planda başlatıp döner, Slurm da işi biter bitmez kapatır. Etkileşimli
bir oturumda (`salloc`) kullanılabilir: `RKA_SIF=/genis/alan/rka.sif python3 tools/rka up --data "$D"`.

Sunucu düğümün yalnız `127.0.0.1` adresini dinler. Hesap düğümüne SSH izni varsa kendi bilgisayarınızda:

```bash
ssh -N -J kullanici@kume -L 8000:127.0.0.1:8000 kullanici@dugum-adi
```

Adres ve anahtar ilk açılışta işin çıktı dosyasına yazılır; anahtar `$D/access_key` dosyasında da durur. Hesap düğümünde
web sunucusu çalıştırmanın serbest olup olmadığını merkezinize sorun. Arayüzsüz veri üretimi için `cluster/truba/`
klasöründeki betikler kullanılmaya devam eder.

## Veriler ve anahtar

| Klasör | İçinde ne var |
|---|---|
| `<veri>/geometries`, `jobs` | geometriler, işler ve sonuçlar |
| `<veri>/datasets`, `models`, `exports` | veri setleri, eğitilmiş modeller, dışa aktarılan görüntüler |
| `<veri>/access_key` | erişim anahtarı |
| `/work` (Docker'da `rka-work` birimi) | ara dosyalar; silinebilir |

- Anahtar ilk başlatmada oluşturulur ve parola yerine geçer. Yenilemek için `rka down`, dosyayı silin, `rka up`. Kendi
  anahtarınızı `RKA_TUNNEL_TOKEN` değişkeniyle de verebilirsiniz (`docker run -e` ya da compose ile; `rka up` dosyadakini kullanır).
- Port yalnız `127.0.0.1` üzerinde açılır. `-p 8000:8000` yazarsanız bütün ağa açılır ve anahtar şifresiz gider; yapmayın.
  Uzaktan kullanım için SSH tüneli kullanın.
- Veri klasörünün kopyası yedeğinizdir.

## Sorunlar

| Belirti | Çözüm |
|---|---|
| `/data klasörüne yazılamıyor` | klasörün sahibi olan kullanıcıyla başlatın: `docker run --user "$(id -u):$(id -g)"`; `rka up` bunu kendisi yapar |
| `Port 8000 dolu` | `rka up --port 8010` |
| Kart var ama işlemciyle açılıyor | `rka doctor`; nedenini ve çözümünü yazar |
| Uzun süre açılmıyor | `docker logs rka`; Apptainer ve yerel çalıştırmada `<veri>/rka.log` |
| Eğitim ya da çözüm sürerken durdurma | `rka down` işleri sayıp durmayı reddeder; `--force` ile yarıda kesilir |

Kurulumu denemek için: `python3 tools/rka/smoke_test.py --port 8000 --key-file ~/rka-data/access_key`. Bir küre çözüp Mie
serisiyle karşılaştırır ve iş listesinde `smoke` adlı bir iş bırakır.
