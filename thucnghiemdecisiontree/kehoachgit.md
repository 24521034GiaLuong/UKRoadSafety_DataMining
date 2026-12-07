# Kế hoạch commit và push Decision Tree

Đã kiểm tra trực tiếp working tree, diff, index, remote, danh mục bàn giao và hash model. Chỉ chuẩn bị; chưa staging, commit hoặc push. Danh sách chính xác nằm tại `danhsachcommit.txt`; bảng cuối tài liệu liệt kê từng file và SHA256.

## Branch và remote

- Branch hiện tại: `feature/decision-tree`, HEAD `b13b54b`.
- Remote: `https://github.com/24521034GiaLuong/UKRoadSafety_DataMining.git`.
- Đã `git fetch origin --prune` thành công. Sau fetch, HEAD và `origin/feature/decision-tree` bằng nhau: ahead0/behind0.
- `origin/main` là `64c2d8f`; branch hiện tại ahead1/behind0 so với main. Chưa có commit mới từ main cần đồng bộ trước khi tạo commit mới.
- Kiểm tra merge-tree chỉ đọc giữa các commit hiện có với origin/main, origin/Random-Forest và origin/Random_Forest_new không phát hiện marker xung đột. Đây là kiểm tra các commit hiện tại; chưa tồn tại commit mới để kết luận merge tương lai chắc chắn thành công.
- Push dự kiến lên đúng `origin/feature/decision-tree`, không push main, không force. Cần fetch/kiểm tra lại ngay trước push nếu remote đã thay đổi.

## Phạm vi chọn

Chọn Notebook chính thức, tám module của thực nghiệm mới, tài liệu riêng, danh mục hash, thiết kế/metadata phù hợp, metrics nhỏ và biểu đồ. Giữ output thật của Notebook. Không đưa bản Notebook thực nghiệm trùng nội dung vào commit; vẫn giữ nguyên trên đĩa để truy vết.

Không chọn `.vscode/settings.json`, README chung, Notebook Random Forest, toàn bộ thay đổi metrics/figures Random Forest và `results/metrics/sosanhmohinh.csv`. Không chọn các source/script tổng hợp nhóm. Các thay đổi Decision Tree cũ ở `src/trucquanhoacayquyetdinh.py`, `src/taobieudobaocao.py`, `results/baocaodecisiontree/`, `results/*/toiuucayquyetdinh/` và `danhmucdoiten.md` cũng để ngoài commit này vì không thuộc bộ Top5/C13 mới đã xác minh.

Không chọn dữ liệu processed, model/joblib/metadata model, checkpoint, ba CSV dự đoán khoảng 50.534MB, metadata huấn luyện có đường dẫn executable cục bộ, backup, .env, .venv, cache. Không xóa hoặc thay nội dung các artifact đó.

Đã thêm `.gitignore` riêng trong experiment để bảo vệ đúng các đường dẫn bị loại; .gitignore gốc giữ nguyên. Trước đây quy tắc `/models/**` gốc không bảo vệ model nằm trong experiment. Các file vẫn tồn tại nhưng bị ignore sau lần chuẩn bị này. `danhmucbangiao.json`, README và báo cáo bước 14 mô tả trạng thái bàn giao trước lần chuẩn bị Git: trường ignored trong danh mục và nhận xét model chưa bị ignore phản ánh thời điểm đó, trước `.gitignore` mới. Quy tắc hiện tại nằm trong kế hoạch này và `.gitignore` riêng; dùng `git check-ignore -v` để kiểm tra.

Đã sửa lỗi mất dấu ở mục 11–12 của báo cáo bàn giao; không thay số liệu. README, mã thực nghiệm, Notebook chính thức, CSV, PNG, model và checkpoint giữ nguyên nội dung trong lần chuẩn bị push này.

## Kiểm tra nội dung và bàn giao ngoài Git

Danh mục SHA256 bước 14 khớp tất cả file được liệt kê trên đĩa. Model chính thức giữ SHA256 `d3b8013aec458e59d76dad039bd2c0e8ea29bedb92c2af24bdf8f24eb94c8ef3`. Không fit, không đánh giá Test hoặc chạy lại thực nghiệm.

Đã rà file dự kiến commit theo mẫu credential và đường dẫn cá nhân; không phát hiện giá trị mật khẩu/API key/token rõ ràng. Với Notebook, kiểm tra source, output văn bản/HTML và metadata, bỏ qua chuỗi PNG base64 khi dò đường dẫn. Một lượt dò JSON thô trước đó có khớp giả; không coi khớp giả là bằng chứng lộ thông tin. Không có kiểm tra tự động nào bảo đảm phát hiện mọi loại bí mật.

Clone sau commit vẫn thiếu ba CSV dữ liệu, model chính thức cùng JSON đi kèm, cây thăm dò, ba pipeline, checkpoint và CSV dự đoán đã loại. Cần gửi riêng gói artifact theo đúng cấu trúc thư mục và đối chiếu `danhmucbangiao.json`; không gửi .env hoặc .venv. Notebook mặc định đọc artifact, không tự tải hoặc huấn luyện để bù file thiếu. Phần tổng hợp nhóm vẫn dùng DT cũ và chưa bị sửa.

## Commit message và lệnh dự kiến

Commit message:

```text
feat(decision-tree): publish Top 5 C13 experiment and handoff documentation
```

Những lệnh dưới đây chưa được thực hiện. Chạy tại gốc repository **sau khi chủ sở hữu xác nhận danh sách**; đọc lại staged diff trước commit:

```powershell
git status --short
git add --pathspec-from-file=thucnghiemdecisiontree/danhsachcommit.txt
git diff --cached --name-status
git diff --cached --stat
git diff --cached --check
git commit -m "feat(decision-tree): publish Top 5 C13 experiment and handoff documentation"
git fetch origin --prune
git rev-list --left-right --count HEAD...origin/feature/decision-tree
git push origin HEAD:refs/heads/feature/decision-tree
```

**Lưu ý định dạng:** `danhsachcommit.txt` có một đường dẫn mỗi dòng, UTF-8 không BOM. Khi kiểm tra sau commit, ahead phải là 1 và behind là 0 nếu remote không đổi. Nếu behind khác 0 hoặc push bị từ chối, dừng push và kiểm tra xung đột; không force và không tự rebase/merge working tree còn thay đổi của nhóm. Không dùng `git add .` hoặc `git add -f`.

## Danh sách chính xác

Các file hỗ trợ kế hoạch cũng được đưa vào danh sách. Hash của chính tài liệu kế hoạch và file danh sách không tự ghi trong bảng để tránh vòng lặp tự tham chiếu; kiểm tra trực tiếp chúng trước staging.

| STT | File | Byte | SHA256 |
|---:|---|---:|---|
| 1 | `notebooks/decision_tree.ipynb` | 9575540 | `88a62430e2e5d75cc5227a30c2563e18a14068b1b11a9239239f84f2ede2da9c` |
| 2 | `thucnghiemdecisiontree/.gitignore` | 421 | `0bce57876214a5908c693fe4b3a9a282e9c89a152ebec4d5dcd3a9149d8dcb5d` |
| 3 | `thucnghiemdecisiontree/README.md` | 11553 | `e7f5ef8c45a31a62e15a3b22c1af3dad2c0052b58c25efb4224c6632c2cef66f` |
| 4 | `thucnghiemdecisiontree/baocaobangiao.md` | 21511 | `1e0d6e38dcfe1995b337eca442d158498c2d9beca0a8c7e042376d08980b2afd` |
| 5 | `thucnghiemdecisiontree/danhmucbangiao.json` | 29046 | `29bdcc7a2a4a64a167f44093fdbc29cb5861d43faaef2e95fa48e5a2bbd15322` |
| 6 | `thucnghiemdecisiontree/danhsachcommit.txt` | 4086 | `(self-reference)` |
| 7 | `thucnghiemdecisiontree/figures/baocao/accuracycot.png` | 169470 | `eb4999066ffdf60da65b7a7f6e183d976ab2897aca45db005f1be01f0a97891c` |
| 8 | `thucnghiemdecisiontree/figures/baocao/accuracyduong.png` | 94805 | `be462603317eb5ee751d7b965e629587efd67ccf8bf5d11042356923ed8f408b` |
| 9 | `thucnghiemdecisiontree/figures/baocao/cayquyetdinh.png` | 1196519 | `5aed7c34e5336d323a131cbb96026a23e33a47d5cfc03ad439c6a0d9a439d333` |
| 10 | `thucnghiemdecisiontree/figures/baocao/chisotheolop.png` | 202906 | `76d6a00869c8433f269212cd0003afd2f2651638873b242d3c770abd9bf41725` |
| 11 | `thucnghiemdecisiontree/figures/baocao/danhsachbieudo.md` | 34616 | `e3b0cee419f7dd8ed3e62c13672c3093835086e300c99a02a049b26b2f94cab7` |
| 12 | `thucnghiemdecisiontree/figures/baocao/duongdifatal.png` | 450913 | `aebf2165766e5cd8fee011ba1aac631094c48c9d03a9acdb437bf9a18708200c` |
| 13 | `thucnghiemdecisiontree/figures/baocao/duongdiserious.png` | 474859 | `f5541a40d110f3ec3ef425850d68b352ed3804a024fb8975241b2f63229b9973` |
| 14 | `thucnghiemdecisiontree/figures/baocao/duongdislight.png` | 471482 | `4311d07ddc1d7fb56d96d219331983cdcc3c36a7d535234c8b0800d99ebc619a` |
| 15 | `thucnghiemdecisiontree/figures/baocao/hoanvitheolop.png` | 346983 | `5c9be564d25445c74640a546273af26f8eea1b567e1fe9cf8c6833e0f04356a0` |
| 16 | `thucnghiemdecisiontree/figures/baocao/informationgain.png` | 478939 | `ce56e4c3bea8deec280a15da0c0a5f59a12ade37a21db135a152b73c7936b00e` |
| 17 | `thucnghiemdecisiontree/figures/baocao/loaiduongvaanhsang.png` | 437242 | `ee660905173e7c4698068af6164f6aa3b03800fc9384057fb54fb5830ef5de9b` |
| 18 | `thucnghiemdecisiontree/figures/baocao/matrannhamlantest.png` | 191905 | `c3fbf25f9c95af6f2f909854fe75ed28b9afdde42f755179b699ee26215fd45c` |
| 19 | `thucnghiemdecisiontree/figures/baocao/matrannhamlantrainvalidation.png` | 342166 | `2e19a393691095c1fe418cc685f3548dfdb7bfc10d837e8dc3f6a0d87a01edd9` |
| 20 | `thucnghiemdecisiontree/figures/baocao/mdichinhthuc.png` | 331235 | `6de0459a6073260d7b5da0a2966436d1db43c60251800e5d9d604c4b48a5e742` |
| 21 | `thucnghiemdecisiontree/figures/baocao/nutgoc.png` | 354046 | `8b96e79a9b1563788fb3383615ba5685ce0bc8260361e40a7d142b64aac479d2` |
| 22 | `thucnghiemdecisiontree/figures/baocao/phanbonhanvanam.png` | 173090 | `a634164c46de893edd8447f42e67ab01ae2163e7e023206a1af99a2fca28274c` |
| 23 | `thucnghiemdecisiontree/figures/baocao/phanbonut.png` | 200625 | `89831b9f1b1096c89073d58b215df21a1590b1aac192d9ff048e262eb5c38641` |
| 24 | `thucnghiemdecisiontree/figures/baocao/phanbothoigian.png` | 437756 | `96526c6c4ab65b779950e65fc99026cca9c5f2de34034ebbf5455b6a52e8c667` |
| 25 | `thucnghiemdecisiontree/figures/baocao/phantichfatal.png` | 257627 | `25570ebaa1e02647e93ac5d65332491b1a473eeb4dd420e4f4411ea081e6f2a9` |
| 26 | `thucnghiemdecisiontree/figures/baocao/solanchia.png` | 114819 | `067323b0dce179649eb3a694ec9b2674b7637ed133b13ae418335d3703adc3a6` |
| 27 | `thucnghiemdecisiontree/figures/baocao/sosanhcauhinh.png` | 407213 | `5d6b7e6adca0280b84fa02f43e18fc19bfb00f7e1c02c17226a6c49d68360b5c` |
| 28 | `thucnghiemdecisiontree/figures/baocao/sosanhphuongan.png` | 247086 | `14dc50a6d089b44325524f95f246df5e8aa146880f0196c5a87844fe4a0906ec` |
| 29 | `thucnghiemdecisiontree/figures/baocao/thoitietvabemat.png` | 451136 | `65d8cf310b30fb4ed1756a72f3adad2012d5aeae13f58ded5cfe19d331a66d64` |
| 30 | `thucnghiemdecisiontree/figures/baocao/thuctevadudoan.png` | 142002 | `7b5831ba9d90212a16eda22c2ef6888b94853062cecb63f2c17a14d34be015a2` |
| 31 | `thucnghiemdecisiontree/figures/baocao/thuctevadudoantheothang.png` | 294013 | `8f4818a51f83c6018d39845dab4b6ae215a38222b62dea5827ea1e8df372b936` |
| 32 | `thucnghiemdecisiontree/figures/baocao/tocdophuongtien.png` | 337489 | `4a82d1785114c16e0873fe76b063b6e5bb4f37fcf61960ee0740ca05ba61d447` |
| 33 | `thucnghiemdecisiontree/figures/baocao/top10cauhinh.png` | 215486 | `a9e2a7508e7d6d3bb5565e858685635b37af16b64ff6cd6dcb21eb53880565d8` |
| 34 | `thucnghiemdecisiontree/figures/baocao/trongsolop.png` | 876198 | `2a1701d5c5703a4e831a5d60d9cd97fbb600b4061cd03377dbdc9451df401a66` |
| 35 | `thucnghiemdecisiontree/figures/hoanvitheolop.png` | 344239 | `a4c455331f2fdab74c7d0eaf14981cd662b5b4b95e1ea56fcf600c35bc39670f` |
| 36 | `thucnghiemdecisiontree/figures/mdithuoctinh.png` | 368077 | `9b9b245d862fd7c68b4548d1ea79a4b50f64008fa3afa584eed2deeae31574f2` |
| 37 | `thucnghiemdecisiontree/kehoachgit.md` | (self-reference) | `(self-reference)` |
| 38 | `thucnghiemdecisiontree/metrics/anhxaphuongan.csv` | 5593 | `c2c369e4c207c6e041579c470eac6ce5da0fc07b806f23ec6d04cc9b7c2ef502` |
| 39 | `thucnghiemdecisiontree/metrics/cautruccay/danhsachnut.csv` | 275925 | `342514e5ea2b685bfddcc2110163019296871a047aa69ac0c2f746ea9c88da94` |
| 40 | `thucnghiemdecisiontree/metrics/cautruccay/duongdidudoan.csv` | 3926 | `db348d1cd8d3daf0d92ed297336850f4a89395f8e7e64b92676a559ccb2dc120` |
| 41 | `thucnghiemdecisiontree/metrics/cautruccay/mdichinhthuc.csv` | 1444 | `5a07be7c20fdbc6ab6aac7dca9ac4e284deb4264aacf6bd008ee55996fc55918` |
| 42 | `thucnghiemdecisiontree/metrics/cautruccay/phanbonutladepth.csv` | 292 | `a4c52dff76c8f84a21a94159c8496111a5972d227de8873c12cc362579a7fc2d` |
| 43 | `thucnghiemdecisiontree/metrics/cautruccay/phantichnutcon.csv` | 34675 | `a9d20a0c4a2ca0055886c2fb82c3f44b071c8cc1b7edaf65b5550ca4c846c2ca` |
| 44 | `thucnghiemdecisiontree/metrics/cautruccay/thongtincay.json` | 39391 | `4acb3bc6b9481f8dbcc3855a3377f07a2d3692985b5e20631123e098aae49182` |
| 45 | `thucnghiemdecisiontree/metrics/cautruccay/tonghopungvien.csv` | 5621 | `dc97f47490956683881b0496b55e28704275c8a16d7d0fd705ec6ad3bfafd456` |
| 46 | `thucnghiemdecisiontree/metrics/cautruccay/ungviennutgoc.csv` | 19264 | `50ac3e95d8f1c3320cdf84869e51102a13ca00b43c8686825f3886f98b3b12d9` |
| 47 | `thucnghiemdecisiontree/metrics/danhgia/chenhlechchiso.csv` | 1587 | `0d8099a6ba422ec109cf0d02ee4cf279e30a2a5e8ee72abf5be447fed4009e59` |
| 48 | `thucnghiemdecisiontree/metrics/danhgia/chisotheolop.csv` | 1030 | `5f375bc745eed4ff0b8ac80dc935ff609ce3c20bc6532414d992ee8f724eeff5` |
| 49 | `thucnghiemdecisiontree/metrics/danhgia/matrannhamlan.csv` | 323 | `433191b4934e026f4167b1e28a337aa59eb7e4951f8691c30164227b2153ee5f` |
| 50 | `thucnghiemdecisiontree/metrics/danhgia/matrannhamlanchuanhoa.csv` | 709 | `3ce62a0e26015a9400aca1260213e5373056c2e1cf99041bcfc4a7dc609399a9` |
| 51 | `thucnghiemdecisiontree/metrics/danhgia/phantichfatal.csv` | 519 | `d5f8ab674edde5730a0992de3402de081c43864262b1d7d0c5c7eac7e850215b` |
| 52 | `thucnghiemdecisiontree/metrics/danhgia/thongtindanhgia.json` | 9281 | `da7688490221f091c6972599d487fdbc88ecf91b13818d202933a43b5fb3d6b0` |
| 53 | `thucnghiemdecisiontree/metrics/danhgia/thuctevadudoan.csv` | 327 | `b99128f7eb7ab9cd89792613e70b0b36e9688a1b01cb3c938d387752420e47b8` |
| 54 | `thucnghiemdecisiontree/metrics/danhgia/thuctevadudoantheothang.csv` | 2621 | `855963294b57c049398c3e130515f4ea7e15772dac4bb75f8495356d416c77d2` |
| 55 | `thucnghiemdecisiontree/metrics/danhgia/tonghopchiso.csv` | 557 | `2e87b4f4aa7a1adc06ddf2a5b00df20e1a5d5c90e93ce824d33fde1ff75930a1` |
| 56 | `thucnghiemdecisiontree/metrics/hoanvitonghop.csv` | 3584 | `2e14d5e48544eb75a322d9f8d3ebe6419f0ad40b78113aaa66a3ff613dc6d695` |
| 57 | `thucnghiemdecisiontree/metrics/hoanvitunglan.csv` | 57057 | `49bb0e337d4f0e876fb8286aeca560969da58a13acc3123561ba69b0b430e147` |
| 58 | `thucnghiemdecisiontree/metrics/huanluyen/ketquathucnghiem.csv` | 117628 | `3bd1d29afe24627a48b80cf4cdbc58c93c214fd8e0e9b783adbcd6c53f56c881` |
| 59 | `thucnghiemdecisiontree/metrics/huanluyen/sosanhphuongan.csv` | 3704 | `6aef3d7a6f1b29219db48c87fd05ca62b92b018fb31f5021374cc174aea564fd` |
| 60 | `thucnghiemdecisiontree/metrics/huanluyen/top10thuoc10.csv` | 10480 | `b30f12136233014b30d548d947299df98b78f30877a63e0a2327058a9498b5c4` |
| 61 | `thucnghiemdecisiontree/metrics/huanluyen/top10thuoc13.csv` | 10936 | `3cd67322f25b6373724c74ce78dbbb32094b9a3c90f731de1b571917118a72a8` |
| 62 | `thucnghiemdecisiontree/metrics/huanluyen/top10thuoc5.csv` | 9764 | `3c26c77b75c459b865229179efdcb188c341d86ed721d9bdd1a529143507df8c` |
| 63 | `thucnghiemdecisiontree/metrics/huanluyen/top10tongthe.csv` | 9994 | `942639f217d02f191ea4d852e97cde46165fd81627fcf73977b377f7e6cefb07` |
| 64 | `thucnghiemdecisiontree/metrics/huanluyen/xephangcauhinh.csv` | 118029 | `8f10a0a32ab0cb8077872c36bb4c53e82097ff4e6b81c041806b5b254571083a` |
| 65 | `thucnghiemdecisiontree/metrics/kehoachthucnghiem.json` | 27165 | `90cf0eeff00ba549381ad7d216ed23c64ffaee923acbf0edfa47a5e91c32a07a` |
| 66 | `thucnghiemdecisiontree/metrics/mdimahoa.csv` | 3129 | `c5115fc37008f3e1fa8351d9e48cd3512a2c6124bfb5773c5277c4d024590e8e` |
| 67 | `thucnghiemdecisiontree/metrics/mdithuoctinh.csv` | 477 | `335fb16f2b49605876aee9238f3e4854f6af5cdc9d18fdc0cc26b199374bb769` |
| 68 | `thucnghiemdecisiontree/metrics/thongtinthamdo.json` | 3630 | `cc2b00902cd592441fdfca2ec59e8f088745b24fdc9f34c1815e72194609b4c7` |
| 69 | `thucnghiemdecisiontree/src/danhgia.py` | 17181 | `70b3101e12034836b18ddeef8bb598aa376b871600e58f13c470b6f82ed7ca7e` |
| 70 | `thucnghiemdecisiontree/src/dudoan.py` | 20690 | `58fbaea65aa3fda8895b84ebf7c3f90a9ae4c4cf294a23b97bb040fa2d2cf0d8` |
| 71 | `thucnghiemdecisiontree/src/huanluyen.py` | 14714 | `1b33dcadb395ddf12609ecec057dcd37ad779c50603ccd9ee0016378673f9b74` |
| 72 | `thucnghiemdecisiontree/src/phantichcay.py` | 29804 | `8a4bcfb61d6a8010e18bb31b4b54e31377cfcc018ab6b95051c6153ef20e9de5` |
| 73 | `thucnghiemdecisiontree/src/phantichthuoctinh.py` | 12640 | `2ef23de7a9692c89eb5e3233a11cc14d2cb60ecdee9c3cca6ac82adf46aedf49` |
| 74 | `thucnghiemdecisiontree/src/thietkethucnghiem.py` | 6787 | `522d30bde6bad7b7aa6ff8d88b84ce6dc4afc5767a3d72a0a354d6c070a703e7` |
| 75 | `thucnghiemdecisiontree/src/tienxuly.py` | 6122 | `25275d41f63a0427a1485a4032cabd70f9823f2a1413959ced8adbacf9da485f` |
| 76 | `thucnghiemdecisiontree/src/trucquanhoa.py` | 49548 | `f76e83e6a5c72b5213cbb910c55c78c00645ccfa542bd97a2b8ce613fce03244` |
| 77 | `thucnghiemdecisiontree/thuvien.txt` | 343 | `d84a7a967f4ce93d67657764f16cda122f2ac17ee18eb032e6928f90306cd182` |
