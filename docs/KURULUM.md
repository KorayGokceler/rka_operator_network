# Kurulum: Windows, Linux, GPU sunucusu, küme

| Yol | Kime uygun | Bölüm |
|---|---|---|
| Windows masaüstü uygulaması | tek kullanıcı, Windows 10/11 | [Windows masaüstü uygulaması](#windows-masaüstü-uygulaması) |
| Konteyner (`rka` komutu) | Linux, WSL2, sunucu, küme | [Konteyner](#konteyner) ve sonrası |
| GPU sunucusu (masaüstü uygulamasından) | model eğitimi, büyük çözümler | [GPU sunucusu](#gpu-sunucusu-masaüstü-uygulamasından) |

Kullanım için [KULLANIM_KILAVUZU.md](KULLANIM_KILAVUZU.md).

Konteyner yolunda ürünün tamamı (çözücü, sunucu, arayüz, model kodu) tek bir imajdadır. İmajı bilgisayarınızda siz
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
| Kiralık GPU sunucusu (SSH tüneli ya da masaüstü uygulamasından bağlantı) | **kiralık sunucuda denenmedi**; uygulamanın bağlantı adımları tek makinede gerçek bir SSH sunucusuyla, sunucu programının yerine bir taklidiyle sınandı |
| Windows masaüstü uygulaması | GitHub Actions'ın Windows sanal makinesinde derlenir ve kurulur (`.github/workflows/desktop.yml`); **Windows'ta gerçek bir bilgisayarda denenmedi** |
| Google Drive bağlantısı | yalnız taklit edilen Google yanıtlarıyla sınandı; **gerçek bir Google hesabıyla denenmedi** |
| macOS, ARM işlemci (x86 öykünmesiyle) | **denenmedi** |
| AMD ve Apple ekran kartları | desteklenmiyor; hesap işlemcide yapılır |

## Windows masaüstü uygulaması

**Windows'ta gerçek bir bilgisayarda denenmedi.**

### Kurucu dosyası

Kurucu `CrestStudio-<sürüm>-windows-x64.exe` adındadır. GitHub deposunda **Actions** sekmesinde `desktop` iş akışını
çalıştırın (**Run workflow**) ve biten koşunun `installer` çıktısını indirin; çıktı 7 gün saklanır. Kurucu dijital
olarak imzalı değildir; Windows bir uyarı gösterebilir.

Gerekenler: 64 bit Windows 10 (1903 ya da yenisi) ya da Windows 11, Microsoft Edge WebView2 (güncel Windows'ta kurulu
gelir). Yönetici hakkı gerekmez; uygulama yalnız kurulumu yapan kullanıcı içindir.

### Kurulum ve bileşenler

Kurucu iki bileşeni kurulum sırasında internetten indirir:

| Bileşen | Ne için | Varsayılan |
|---|---|---|
| Geometri bileşeni (Gmsh 4.15.2, GPL lisanslı) | şekil üretimi, CAD içe aktarma, ağ | işaretli |
| NVIDIA GPU desteği (yaklaşık 3 GB) | model eğitimi ve tahmini NVIDIA kartında | işaretsiz |

Geometri bileşeni kurulmazsa şekil üretimi ve CAD içe aktarma çalışmaz. Sonradan eklemek için PowerShell'de:

```powershell
cd "$env:LOCALAPPDATA\Programs\Crest Studio\desktop"
..\runtime\python.exe -m crest_desktop.components gmsh     # ya da: cuda
..\runtime\python.exe -m crest_desktop.components check    # kurulu olanları yazar
```

### Klasörler, günlük, kaldırma

| Ne | Nerede |
|---|---|
| Program | `%LOCALAPPDATA%\Programs\Crest Studio` |
| Verileriniz (geometriler, işler, veri setleri, modeller) | `%LOCALAPPDATA%\Crest Studio` |
| Günlük dosyası | `%LOCALAPPDATA%\Crest Studio\logs\crest-studio.log` (konsol çıktısı: `crest-studio.out`) |

Kaldırmak için Windows **Ayarlar > Uygulamalar > Crest Studio > Kaldır**. Program klasörü silinir, veri klasörü kalır;
istemiyorsanız elle silin. Pencere kapandığında süren çözüm ve eğitim işleri devam eder, bir sonraki açılışta bulunur.

Uygulama yalnız bu bilgisayarın `127.0.0.1` adresinde, rastgele bir kapıda ve her açılışta yeni bir erişim anahtarıyla
çalışır; ağdan erişilemez.

## Konteyner

### Gerekenler

- x86-64 işlemci, AVX2 ile (Intel'de 2013, AMD'de 2017 sonrası çoğu model).
- Disk: işlemci imajı için en az 10 GB, CUDA imajı için 30 GB boş yer (tahmin). Veri setleri ayrıca.
- Ekran kartı isteğe bağlıdır. Güncel CUDA imajı (CUDA 13.2) NVIDIA Turing kuşağı (RTX 20, T4) ya da yenisini ve **580 ya
  da yeni sürücü** ister. Kart uygun değilse `rka up` nedenini yazar ve işlemciyle başlatır.
- İmaj hazırlanırken internet gerekir; sonra gerekmez.

### Windows (WSL2 + Docker Desktop)

Masaüstü uygulaması yerine konteyner kullanmak isterseniz (bu yolda çözücü WSL2 içindeki konteynerde çalışır):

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

### Linux (NVIDIA kartıyla ya da kartsız)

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

### Kiralık sunucuda konteyner (SSH tüneli)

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

### Küme (Apptainer)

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

### Veriler ve anahtar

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

### Sorunlar

| Belirti | Çözüm |
|---|---|
| `/data klasörüne yazılamıyor` | klasörün sahibi olan kullanıcıyla başlatın: `docker run --user "$(id -u):$(id -g)"`; `rka up` bunu kendisi yapar |
| `Port 8000 dolu` | `rka up --port 8010` |
| Kart var ama işlemciyle açılıyor | `rka doctor`; nedenini ve çözümünü yazar |
| Uzun süre açılmıyor | `docker logs rka`; Apptainer ve yerel çalıştırmada `<veri>/rka.log` |
| Eğitim ya da çözüm sürerken durdurma | `rka down` işleri sayıp durmayı reddeder; `--force` ile yarıda kesilir |

Kurulumu denemek için: `python3 tools/rka/smoke_test.py --port 8000 --key-file ~/rka-data/access_key`. Bir küre çözüp Mie
serisiyle karşılaştırır ve iş listesinde `smoke` adlı bir iş bırakır.

## GPU sunucusu (masaüstü uygulamasından)

Masaüstü uygulaması kendini sizin kiraladığınız (ya da kurumunuzun) bir Ubuntu sunucusuna kurar, orada başlatır ve SSH
tüneliyle penceresinde açar. **Kiralık bir sunucuda denenmedi.**

### 1. Sunucu

- x86-64, Ubuntu; NVIDIA kartı ve **NVIDIA sürücüsü kurulu** olmalı (`nvidia-smi` kartı göstermeli). Kart yoksa her şey
  işlemcide yapılır.
- Python 3.10 ya da yenisi.
- En az 12 GB boş disk (kurulum); veri setleri ayrıca.
- İlk kurulumda internet (Python paketleri indirilir). Root kullanıcıyla bağlanılırsa uygulama gerekli sistem
  paketlerini `apt-get` ile kurar (`python3-venv`, `libgomp1`, Gmsh'in kullandığı grafik kitaplıkları); root değilse
  bunları sunucu yöneticisi kurmalıdır.
- Sunucuda dışarıya port açmayın; yalnız SSH yeterlidir.

### 2. SSH anahtarı

Parola ile giriş kullanılmaz; anahtar gerekir. Anahtarınız yoksa kendi bilgisayarınızda (PowerShell):

```powershell
ssh-keygen -t ed25519            # parolayı boş bırakın ya da anahtarı ssh-agent'a ekleyin
type $env:USERPROFILE\.ssh\id_ed25519.pub
```

Çıkan satırı sunucu sağlayıcınızın "SSH anahtarı" alanına ekleyin. `ssh` yoksa Windows **Ayarlar > İsteğe bağlı
özellikler > OpenSSH İstemcisi** ekleyin.

### 3. Bağlanma

Uygulamada sağ üstteki menüden **Bu bilgisayar ya da GPU sunucusu…** seçin, **Sunucu (SSH adresi)** alanına
`kullanıcı@adres` (ya da sağlayıcının verdiği `ssh ... -p ... -i ...` satırını) yazın ve **Bağlan**. İlk bağlantıda
sunucunun kimliği kaydedilir; sonradan değişirse bağlantı reddedilir.

### 4. Sunucuda ne nereye kurulur

Her şey tek bir klasördedir: `/workspace` yazılabiliyorsa `/workspace/crest-studio`, değilse `~/crest-studio`.

| Klasör / dosya | İçindeki |
|---|---|
| `app/<kimlik>/` | uygulama dosyaları ve sunucu için derlenmiş çözücü |
| `venv/` | Python ortamı (sunucuda CUDA ile çalışan bir PyTorch varsa o kullanılır) |
| `data/` | geometriler, işler, veri setleri, modeller: **yedeklemeniz gereken klasör** |
| `work/` | ara dosyalar |
| `access-key` | sunucudaki uygulamanın erişim anahtarı (yalnız sizin okuyabildiğiniz) |
| `setup.log`, `server.log`, `server.pid` | kurulum ve sunucu günlükleri, süreç numarası |

Uygulama sunucunun yalnız `127.0.0.1:8765` adresini dinler; Google girişi için 8766 kapısı da tünelden geçirilir.

### 5. Durdurma ve silme

Pencereyi kapatmak sunucudaki uygulamayı **durdurmaz**; süren eğitim devam eder. Durdurmak için önce süren eğitimi
arayüzden **Durdur**, sonra:

```bash
ssh kullanıcı@adres 'kill "$(cat ~/crest-studio/server.pid)"'     # /workspace varsa /workspace/crest-studio
```

Kiralık sunucuyu silmeden önce `data/` klasörünü indirin. Uygulamayı sunucudan kaldırmak için `crest-studio`
klasörünü silmek yeterlidir. Saatlik ücretli sunucularda makineyi kapatmayı unutmayın; uygulamayı durdurmak ücreti
durdurmaz.

## Google Drive bağlantısı (bir kez)

Veri seti sayfasındaki **Google Drive’dan ekle** düğmesi, Google'ın masaüstü uygulamaları için dosya seçme akışını
kullanır. Uygulama yalnız sizin seçtiğiniz dosyaları görür (`drive.file` kapsamı); giriş bilgisi diske yazılmaz.
Bunun için kuruluşunuzun kendi Google Cloud istemcisi bir kez oluşturulur. Aşağıdaki adımlar Google'ın güncel
sayfalarından denetlenmedi; ekran adları değişmiş olabilir. Resmi kılavuz:
<https://developers.google.com/workspace/drive/picker/guides/desktop-mobile-picker>

1. <https://console.cloud.google.com> adresinde bir proje oluşturun.
2. **APIs & Services > Library** bölümünden **Google Drive API** ve **Google Picker API** hizmetlerini etkinleştirin.
3. **OAuth consent screen** (Google Auth Platform) ayarını yapın: Google Workspace kuruluşunda kullanıcı türü
   "Internal"; kişisel hesapta "External" seçin ve kullanacak hesapları "Test users" listesine ekleyin. Kapsam olarak
   yalnız `https://www.googleapis.com/auth/drive.file` ekleyin.
4. **Credentials > Create credentials > OAuth client ID**, uygulama türü **Desktop app**. Oluşan istemcinin JSON
   dosyasını indirin.
5. Uygulamada **Veri ve eğitim > Veri seti > Kaynaklar** bölümünde **Google Drive’dan ekle**, sonra **İstemci dosyasını
   seç** ile bu dosyayı yükleyin. Dosya veri klasörüne `google_client.json` adıyla kaydedilir (başka bir yol için
   `RKA_GOOGLE_CLIENT` ortam değişkeni). Dosyayı paylaşmayın, depoya koymayın.

Bağlantı, uygulamanın çalıştığı bilgisayardaki tarayıcıdan kurulur: masaüstü uygulaması için tasarlanmıştır (bu
bilgisayarda ya da GPU sunucusuna bağlıyken). Docker konteynerinde kurulamaz; Apptainer ile denenmedi. Bu durumda
dosyaları indirip klasörünü ekleyin.
