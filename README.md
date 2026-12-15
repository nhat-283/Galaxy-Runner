# Galaxy Runner - ban phi thuyen kieu Jetpack Joyride, dieu khien bang tay

## Cai dat va chay
    python -m pip install -r requirements.txt
    python galaxy_runner.py            (--cam 1 doi camera, --swap doi tay trai/phai, --nocam choi bang phim)
Lan dau chay se tu tai model hand_landmarker.task (~7MB) can internet.

## Dieu khien
- Tay TRAI nhich len/xuong -> phi thuyen bay len/xuong (che do tuong doi: vi tri tay luc bat dau = giua man hinh, bam C de can lai)
- Tay PHAI co nhe cac ngon tay -> ban; giu nguyen la tu dong ban lien tuc. Bat tay phai len nhanh = 1 phat
- Vong nang luong (ULT) day -> 2 ngon tro + 2 ngon cai cua hai tay cham nhau (giu ~0.25s) = xung EMP (xoa man hinh, gay sat thuong boss)
- Phim: W/S hoac mui ten, SPACE ban, E ult, R choi lai, C can tay, T doi trai/phai, ESC thoat

## Luat choi
- Ne zapper (tia dien), ten lua (co canh bao "!" truoc), laser, may bay dich va dan cua chung. Nhat xu, tim (+HP), sao (Overdrive 7s: ban 3 tia, bat tu).
- Moi man dai ~260m roi boss xuat hien: SENTRY CORE, ROCK MAW, MAGMA WYRM, VOID SEER. Ha boss de sang man ke tiep (hoi 1 tim, +20 xu).
- Qua man 4 se lap lai voi boss manh hon.
- Tinh chinh trong file: CURL_ON/CURL_OFF (do nhay ban), CTRL_RANGE (tay trai di chuyen it hay nhieu), STAGE_M (do dai man).

## Ghi cong (xem THIRD_PARTY_NOTICE.md)
Hieu ung pixel (no, dan, xu, set, cong dich chuyen...) trong assets/fx duoc xuat tu thu vien pixelfx
https://github.com/patch-gg/pixelfx (giay phep MIT).

## Moi man co bo rieng (ban cap nhat)

| Man | Phi thuyen / vu khu | Bay | Ke dich | Hieu ung nen |
|---|---|---|---|---|
| 1 LAB-01 | FALCON - dan xanh | Tia dien, laser, ten lua | Fighter | Tia lua han, hoi nuoc, den nhap nhay |
| 2 ASTEROID-4 | PROSPECTOR - ban 2 nong | Dam da, sao bang (co canh bao) | Raider (ban 3 tia) | Bui, thien thach nen, sao bang |
| 3 MAGMA-9 | PHOENIX - dan do xuyen 2 muc tieu | Phun dung nham, ten lua, laser | Wisp (lua duoi theo) | Tro bay, nhiet lam mo hinh, anh dung nham |
| 4 VOID-0 | NEBULA - dan 3 huong | Ho den hut, tuong nang luong co khe | Wraith (an hien, dich chuyen) | Vet toc do, ky tu, nhieu loan hinh |

Moi man xong boss se doi sang phi thuyen moi.


## Da phuong thuc (Multimodal Gesture Recognition)

Game ket hop 3 nguon du lieu, va HOP NHAT chung de quyet dinh hanh dong:

| Phuong thuc | Cong nghe | Dung de |
|---|---|---|
| Ban tay (hinh anh) | MediaPipe HandLandmarker | bay, ban, ULT |
| Khuon mat (hinh anh) | MediaPipe FaceLandmarker (blendshape eyeBlink) | Man 1, luc danh BOSS: bom flash -> phai NHAM MAT luc no |
| Giong noi (am thanh) | Vosk (offline) + sounddevice | Man 2: tuong da A/B/C -> HO dung ky tu |

Luat hop nhat: hô ky tu chi duoc tinh khi TAY PHAI dang hien trong camera (giong noi + cu chi).

### Man 1 - bom flash (boss SENTRY CORE nem dung 1 qua ngay khi xuat hien; luc do boss va dich KHONG ban dan)
Bom bay vao, dung lai, keu bip 3 lan cham + 1 lan nhanh roi no. Nham CA HAI mat luc no = khong sao, +20 nang luong.
Mo mat = choang trang 2.6 giay (tau lai cham) va mat 1 tim. Nghe tieng "ting" thi mo mat.
So "MAT" tren bang thong tin la muc nham (0 = mo, 1 = nham); neu may ban khong nhan, doi hang EYE_ON (dau file).
Khong co camera/mat: bam X de bat/tat gia lap nham mat.

### Man 2 - tuong da (bullet-time)
Tuong da A/B/C troi vao. Khi tuong vao vung gan, THOI GIAN CHAM LAI va mot vong tron bat dau thu nho dan vao ky hieu.
Ban co the ho BAT KY LUC NAO trong luc cham: ho dung chu thi tuong vo.
Ho cang SAT tuong (vong cang nho) thi thuong cang nhieu: xanh +5 xu, xanh la +12, vang HOAN HAO +25 xu va nhieu nang luong.
Ho sai = mat 1 tim (tuong van troi tiep); de tuong cham toi tau = mat 1 tim. Phim du phong: 1=A 2=B 3=C.

### Cai giong noi (tuy chon)
    python -m pip install -r requirements-voice.txt
Lan dau chay se tu tai model ~40MB. Neu nhan sai chu, sua bang LETTER_WORDS dau file. Tat: --novoice. Tat nhan dang mat: --noface.

Meo giong noi: ho TU DAI "ALPHA" (A), "BRAVO" (B), "CHARLIE" (C) se de nhan hon ho chu don a/b/c.
Dong "GIONG" tren bang thong tin hien chu micro nghe duoc; thanh ngang la muc am luong micro (neu khong nhuc nhich = micro sai thiet bi/qua nho).

## Neu micro khong nhan
1. `python -m pip install -r requirements-voice.txt`, chay game, nhin cua so lenh: phai co dong "Giong noi: SAN SANG, micro = ...".
2. Neu bao loi/khong thay: Windows > Settings > Privacy & security > Microphone > bat "Let desktop apps access your microphone".
3. Liet ke micro: `python galaxy_runner.py --mics`, roi chon: `python galaxy_runner.py --mic 2` (so trong ngoac vuong).
4. Thanh am luong o dong GIONG phai nhay khi ban noi. Neu panel bao "MIC KHONG CO TIENG" tuc la dang dung sai micro.

## Phim test nhanh
N = bo qua man hien tai (sang man ke tiep), B = nhay toi boss, 1/2/3 = A/B/C, X = gia lap nham mat.
Bat dau o man bat ky: python galaxy_runner.py --stage 2   (1-4)

## Am thanh hieu ung
pixelfx chi co hinh anh, khong co file am thanh, nen tieng ban/no/nhat xu/trung dan/mat tim/ULT/pha cua duoc tao bang code (class `Sfx`), can `sounddevice` (da them vao requirements.txt). Tat bang `--nosound`.

### Dung am thanh that (pixelfx.io, CC0)
Tai cac file WAV tai https://pixelfx.io/sfx/ roi chep vao `assets/sfx/` dung ten: `shoot-retro` (ban), `explosion`, `explosion-small`, `coin`, `hit`, `hurt`, `rock-crumble` (cua da vo), `powerup`. File nao co se thay tieng tong hop tuong ung, file nao thieu van dung tieng tong hop.

Da kem san 10 file CC0 tu pixelfx.io trong `assets/sfx/` (shoot-retro, explosion, explosion-small, bomb-fuse, coin-soft, hit, hurt, zap, rock-crumble, powerup; giay phep: `assets/sfx/LICENSE-CC0.txt`). `bomb-fuse` phat khi boss nem bom flash. Tieng ULT va tieng ULT day la tieng tong hop (khong dung file).
Tieng xu dung `coin-custom.wav` (file nguoi dung gui). Cua so game mo to 1.5x, bam F de toan man hinh (bam lai de thu nho).
Mac dinh chi hien khung game (cua so ~1368x570). Bam P de hien lai khung camera va bang thong tin, F de toan man hinh.
Game chay 60 FPS: camera va nhan dang tay/mat chay o luong rieng (toc do theo camera, thuong 30 FPS), con ve hinh va logic game chay doc lap 60 FPS.

## Bom flash (de nham mat hon) va nhac nen
- Chi can nham mat BAT KY LUC NAO trong 1.1 giay cuoi truoc khi bom no la an toan (khong can nham dung khoanh khac no). Ngon lua: nguong nham mat 0.40, giu 0.1s; bom no sau 1.8s voi 4 tieng bip; hien chu "DA NHAM MAT! GIU YEN" khi da nhan.
- Nhac nen chiptune tu tong hop, moi man mot bai (nhip va giong khac nhau), tu doi khi qua man. Bam **M** de tat/bat nhac. Muon dung nhac that: dat `assets/music/stage1.wav` ... `stage4.wav` (hoac `music.wav`).

## Phiên bản 3: giao diện mới, cốt truyện, ULT riêng từng màn
- **Hình mới:** tàu người chơi (Falcon, Prospector, Phoenix, Nebula), kẻ địch và 2 boss (Sentry Core, Rock Behemoth) dùng hình cắt từ bộ asset; boss màn 3 PYROCLASTIC WYRM (góc 3/4) và màn 4 OBLIVION SINGULARITY có hình riêng cho phase 2 và đạn riêng (cầu dung nham, xoáy hư vô). Tàu đã thu nhỏ (hitbox 24x9).
- **Chữ tiếng Việt có dấu:** dùng font Fira Sans (giấy phép OFL, trong `assets/fonts/`) qua thư viện Pillow. Thiếu Pillow thì game tự dùng chữ không dấu.
- **Cốt truyện:** đoạn mở đầu 5 trang (SPACE hoặc co tay phải: tiếp, ENTER: bỏ qua, `--nostory` để tắt), thẻ giới thiệu đầu mỗi màn, lời thoại boss, 4 mảnh năng lượng (góc trên phải), cảnh kết khi đủ 4 mảnh rồi sang vòng mới.
- **ULT riêng từng màn** (giữ cử chỉ 0,3 giây khi thanh ULT đầy, hoặc phím E). Khi kích hoạt có đoạn phim ngắn khoảng 1,9 giây:

| Màn | ULT | Cử chỉ | Tác dụng |
|---|---|---|---|
| 1 LAB-01 | EMP QUÁ TẢI | Hai tay chạm đầu ngón trỏ và ngón cái | Xóa đạn, địch, bẫy; boss -14% |
| 2 ASTEROID-4 | MŨI KHOAN ĐỊA CHẤN | Hai nắm đấm chụm sát nhau | 4 giây bất tử, tăng tốc, nghiền đá thành xu, phá cổng đá |
| 3 MAGMA-9 | PHƯỢNG HOÀNG LỬA | Hai bàn tay xòe, cổ tay chạm nhau | Hồi 1 tim, mưa cầu lửa, 6 giây bắn lửa xuyên giáp |
| 4 VOID-0 | ĐIỂM KỲ DỊ HƯ VÔ | Hai tay giơ chữ V | Hố đen hút địch, đạn, xu trong 3 giây rồi nổ |

- **Chướng ngại và cơ chế mới:** màn 1 tháp pháo laser (bắn vỡ được), cửa chắn an ninh có khe di chuyển; màn 2 mưa sao băng, tinh thể quặng (bắn vỡ ra 8 xu); màn 3 sóng dung nham dâng nửa màn hình, cầu lửa nảy; màn 4 vết nứt không gian (đường chéo, có cảnh báo), cổng warp (bay qua tâm: +22 năng lượng, +10 xu). Vật phẩm mới: **khiên năng lượng** đỡ 1 đòn.
- Số sát thương lên boss, viền đỏ nhấp nháy khi còn 1 tim.
- Boss, kẻ địch và tàu có chuyển động: lơ lửng, nghiêng theo hướng bay, thở phồng xẹp, rồng vỗ cánh, hố đen xoay (phase 2 xoay tròn), lõi phát sáng nhấp nháy và gồng mình trước khi bắn.
- **Quái nhỏ mới (3 loại mỗi màn, hình riêng + đạn riêng):**

| Màn | Trinh sát | Tinh nhuệ | Hạng nặng (có thanh máu) |
|---|---|---|---|
| 1 LAB-01 | Zap Probe: lượn sóng, bắn tia điện | Shock Sentry: dừng lại, bắn 3 tia laser | Lab Mech-Titan: bám theo tàu, phóng tên lửa |
| 2 ASTEROID-4 | Rock Mite: chạy zíc zắc, bắn mảnh đá | Ore Raider: bắn 3 thiên thạch | Crag Crusher: ném tảng đá theo đường cong |
| 3 MAGMA-9 | Flame Wisp: đuổi theo tàu | Inferno Bat: bổ nhào, phun dung nham | Magma Behemoth: ném bom dung nham |
| 4 VOID-0 | Void Eye: bắn 3 viên hư vô | Dark Phantom: ẩn hiện, bắn 2 tia vũ trụ | Abyssal Leviathan: bắn hố đen nhỏ (hút tàu nhẹ) |

### Chiêu thức boss (phiên bản 3.1)
Mỗi boss có 3 chiêu thường + 2 chiêu mới khi sang phase 2, không lặp lại chiêu liền nhau, có cảnh báo trước (làn đỏ nhấp nháy, dấu đỏ dưới sàn/trần). Hiệu ứng lấy thêm từ pixelfx: lightning-strike, chain-lightning, charge-up, earth-spike, quake, dirt-explosion, fire-breath, flame-pillar, fire-tornado, fire-ring, black-hole, shadow-tendrils, dark-explosion, void-orb, implosion, big-explosion, rune-circle, ball-lightning.

| Boss | Chiêu thường | Phase 2 thêm |
|---|---|---|
| SENTRY CORE | Loạt đạn laser, mưa tên lửa, bão sét (né làn) | Xoáy đạn điện, pháo plasma khổng lồ |
| ROCK BEHEMOTH | Ném đá tảng (vỡ thành mảnh), húc đầu, gai đá trồi lên | Mưa thiên thạch, tường đá có khe |
| PYROCLASTIC WYRM | Hơi thở dung nham, cột lửa phun trào, mưa cầu lửa | Bổ nhào rực lửa, lốc xoáy lửa |
| OBLIVION SINGULARITY | Quả cầu hư vô (nổ thành vòng đạn), tia hủy diệt hình quạt, xúc tu bóng tối | Lực hút chân không, bão vết nứt |

## Hoạt ảnh boss theo khung hình (v4)
Mỗi boss có 20 frame (`assets/sprites/ba_<boss>_NN.png`): idle, nạp chiêu, ra chiêu, trúng đòn, nổ khi bị hạ.
Game tự chọn frame theo chiêu đang tung (`BA_ATK`), phase 2 đổi tông màu, lúc bị hạ phát frame nổ rồi mờ dần.

### Chiêu húc / lao (v4.1)
Rock Behemoth `charge` và Pyroclastic Wyrm `dive` dùng 10 frame riêng (`ba_rock_20..29`, `ba_wyrm_20..29`):
nạp → lao tốc độ cao → va chạm (rung màn hình, nổ) → khựng → hồi phục. Va chạm lúc lao gây sát thương cho người chơi.

### v4.2 – rồng mới + quái đứng dưới đất
- Pyroclastic Wyrm dùng bộ 20 frame mới (bay, lao húc, vuốt/quật đuôi, bị đánh, gục).
- Quái có chân (Mite, Raider, Crusher – màn 2; Behemoth – màn 3; Levi rắn – màn 4) giờ đứng/chạy trên mặt sàn,
  có 3 frame: đứng – nạp chiêu – tung chiêu (`assets/sprites/ma_<quái>_0..2.png`).

### v5 – đổi sprite + làm nét
- Màn 3: tàu chính thay bằng tàu Phoenix mới (ship2); quái "người lửa" (Wisp) → máy bay đỏ (kamikaze, đuổi theo tàu).
- Màn 4: quái rắn Levi → máy bay xanh Overlord (bắn hố đen).
- Đồ họa: giảm bloom, bỏ vạch quét ngang, vignette nhẹ hơn, thêm lọc làm nét.
- Rồng khi ra chiêu giữ tư thế F01 (không quay đầu), chỉ dùng frame lao khi húc.
- Mọi sprite (quái, boss, tàu) được làm nét khi nạp (unsharp mask) và xoay bằng nội suy cubic.
- Màn 3: Behemoth (người dung nham) → máy bay đỏ alien, bay và ném bom; Màn 4: Phantom dùng sprite mới đứng thẳng, quay đúng hướng.
- Kiểu 'mịn, viền cứng': tàu/quái/boss cắt viền cứng + làm nét; bỏ xoay/co giãn liên tục của quái và boss; quầng sáng nhẹ hơn.

### v6
- Màn 3 ULT: đoạn phim dùng tàu Phoenix góc 3/4; khi ULT tàu đổi sang hình "firing" (cánh lửa + 2 tia).
- Boss màn 1 ném bom flash theo bộ hình mới: bay → nạp điện → nứt → nổ sáng hình sao → sóng EMP → tan thành hạt vàng.
- Cột trượt màn 1 vẽ lại: thân kim loại có tấm ghép, ống năng lượng xanh phát sáng, nắp sọc vàng đen, tia điện ở mép cửa.

### v7
- Màn đá: Raider và Crusher (người đá) đứng yên một chỗ trên mặt đất, trôi theo nền và bắn từ chỗ đứng.
- Bắn vỡ đá to → văng ra 5 viên đá nhỏ (đá vừa → 3 viên).
- Màn lửa: quả cầu lửa rơi/nảy thay bằng đàn phi thuyền alien đỏ nhỏ bổ nhào từ trần hoặc sàn rồi bay ngang lao vào tàu.

### v8
- Map lửa: bỏ đàn phi thuyền rơi/bổ nhào (thay vào là thêm mạch dung nham, sóng lava, quái).
- Map đá: đá vỡ trở lại như bản đầu (đá to vỡ ra 2 viên nhỏ).
- Map hư vô: bỏ cột tím, thay bằng SAO XUNG – lõi sáng bắn 2 tia quét xoay vòng (nét đứt cảnh báo trước 0,9 s); né theo nhịp quay hoặc bắn 16 phát để tắt (+14 năng lượng).
- Sửa v8: map lửa bỏ con dơi (Bat), thay bằng phi thuyền alien đỏ nhỏ (Drone) bay lượn và bắn tia dung nham; quả cầu lửa nảy được trả lại như cũ.

### v9
- Laser quét ngang: vẽ lại ở độ phân giải cao – pháo gắn tường có nòng, giai đoạn cảnh báo nạp năng lượng (hạt hút vào nòng + tia ngắm nét đứt), khi bắn là tia nhiều lớp theo màu từng map, lõi gợn sóng, vòng năng lượng chạy dọc tia.
- Khiên: bong bóng lưới lục giác xanh có viền sáng và vệt quét xoay; khi đỡ đòn thì nở ra, nhấp nháy rồi vỡ tan.

### v10
- Laser đổi sang màu đỏ ở mọi map.
- Map 3 (Magma-9) và map 4 (Void-0): nền là 3 cảnh vẽ (assets/bg) nối mềm thành dải cuộn chậm, vẽ ở độ phân giải màn hình;
  trần/sàn mới: map 3 là đá bazan răng cưa có khe dung nham + dòng lava dưới đáy, map 4 là sàn đá cổ có ký tự rune phát sáng + tinh thể tím treo trần. Bỏ cửa sổ/cột/ống kiểu trạm không gian ở 2 map này.
- Map 3/4: bỏ viền trần/sàn, nền tranh phủ toàn màn hình (giới hạn bay trên/dưới vẫn như cũ).
- Map 3: sàn mới kiểu bệ đá/kim loại có sọc vàng đen, nẹp bu lông, khe giữa là dung nham phát sáng (chỉ sàn, trần để trống).
- v11: Map 3 sàn đá bazan liền mạch (phiên đá, khe nứt, sỏi), đã bỏ phần dung nham ở giữa.
