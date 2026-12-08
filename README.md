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
