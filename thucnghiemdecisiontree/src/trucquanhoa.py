"""Xuất biểu đồ từ kết quả đã lưu; không huấn luyện hoặc chạy inference."""

import argparse
import hashlib
import json
import textwrap
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, PercentFormatter
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
AREA = ROOT / "thucnghiemdecisiontree"
FINAL = AREA / "figures/baocao"
LABELS = ["Slight", "Serious", "Fatal"]
COLORS = dict(zip(LABELS, ["#2563eb", "#d97706", "#dc2626"]))
BLUE, TEAL, GRAY = "#2563eb", "#0f766e", "#64748b"
VARIANTS = ["thuoc13", "thuoc10", "thuoc5"]
VARIANT_COLORS = ["#64748b", "#9333ea", "#0f766e"]
SPLITS = ["train", "validation", "test"]
SPLIT_NAMES = ["Train", "Validation", "Test"]
COUNTS = FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", "."))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wrap(value, width=25):
    return "\n".join(textwrap.wrap(str(value), width=width, break_long_words=False))


def feature_name(value):
    return str(value).replace("numeric__", "").replace("categorical__", "")


def style(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, alpha=0.18)


def class_legend(fig):
    fig.legend(handles=[Patch(color=COLORS[label], label=label) for label in LABELS],
               loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=3, frameon=False)


class Figures:
    def __init__(self, output, headings):
        self.output, self.headings, self.entries = output, headings, []

    def register(self, name, title, sources, role, meaning, finding, section, main=False,
                 word=False, reused=False):
        self.entries.append(dict(name=name, title=title.replace("\n", " — ").replace("|", " / "), sources=sources, role=role,
                                 meaning=meaning, finding=finding, section=self.headings[section-1],
                                 main=main, word=word, reused=reused))

    def save(self, fig, name, title, sources, role, meaning, finding, section,
             main=False, word=False, note="", legend=False):
        fig.suptitle(title, fontsize=17, fontweight="bold", y=0.985)
        if legend:
            class_legend(fig)
        footer = None
        if note:
            width = max(45, int(fig.get_figwidth()*12))
            footer = fig.text(0.5, 0.012, "\n".join(textwrap.fill(line, width=width) for line in note.splitlines()), ha="center", va="bottom", fontsize=10)
            while footer.get_window_extent(fig.canvas.get_renderer()).width > fig.bbox.width*.96:
                width -= 3
                footer.set_text("\n".join(textwrap.fill(line, width=width) for line in note.splitlines()))
        bottom = max(.075, footer.get_window_extent(fig.canvas.get_renderer()).height/fig.bbox.height+.035) if footer else .025
        fig.tight_layout(rect=(0.01, bottom, 0.99, 0.89 if fig.legends else 0.94),
                         w_pad=3, h_pad=3)
        fig.canvas.draw()
        for text in [fig._suptitle, footer]:
            if text is not None:
                box=text.get_window_extent(fig.canvas.get_renderer())
                assert box.x0>=0 and box.y0>=0 and box.x1<=fig.bbox.width and box.y1<=fig.bbox.height, name
        target = self.output / name
        with target.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=300, facecolor="white")
        plt.close(fig)
        self.register(name, title, sources, role, meaning, finding, section, main, word)
        print("SAVED", name, flush=True)


def grouped_counts(data, column, order=None):
    result = pd.crosstab(data[column], data.severity).reindex(columns=LABELS, fill_value=0)
    if order is not None:
        result = result.reindex(order, fill_value=0)
    assert int(result.to_numpy().sum()) == len(data)
    return result


def stacked(ax, table, title, normalize=False, horizontal=False, labels=None):
    values = table.div(table.sum(axis=1), axis=0).mul(100) if normalize else table
    totals = table.sum(axis=1)
    names = labels if labels is not None else [str(value) for value in table.index]
    names = [wrap(name + (" *" if totals.iloc[i] < 30 else ""), 25) for i, name in enumerate(names)]
    positions, base = np.arange(len(table)), np.zeros(len(table))
    for label in LABELS:
        if horizontal:
            ax.barh(positions, values[label], left=base, color=COLORS[label], height=0.72)
        else:
            ax.bar(positions, values[label], bottom=base, color=COLORS[label], width=0.78)
        base += values[label].to_numpy()
    ax.set_title(title)
    if horizontal:
        ax.set_yticks(positions, names)
        ax.invert_yaxis()
        ax.set_xlabel("Tỷ lệ trong nhóm (%)" if normalize else "Số vụ tai nạn")
        style(ax, "x")
        if normalize:
            ax.set_xlim(0, 100)
        else:
            ax.xaxis.set_major_formatter(COUNTS)
        for i, n in enumerate(totals):
            ax.text(101 if normalize else float(n)*1.01, i, f"n={n:,}", va="center", fontsize=8)
        if normalize:
            ax.set_xlim(0, 122)
            ax.set_xticks([0, 25, 50, 75, 100])
        else:
            ax.set_xlim(0, max(totals)*1.25)
    else:
        ax.set_xticks(positions, names)
        if len(table)>15:
            ax.tick_params(axis="x",labelrotation=90,labelsize=9)
        ax.set_ylabel("Tỷ lệ trong nhóm (%)" if normalize else "Số vụ tai nạn")
        style(ax)
        if normalize:
            ax.set_ylim(0, 110)
            ax.set_yticks([0, 25, 50, 75, 100])
            for i, n in enumerate(totals):
                ax.text(i, 102, f"{n:,}", ha="center", rotation=90 if len(table)>10 else 0, fontsize=7)
        else:
            ax.yaxis.set_major_formatter(COUNTS)
            ax.set_ylim(0, float(totals.max())*1.18)


def eda(figures, train):
    source = ["data/processed/huanluyen.csv"]
    role = "EDA Train 2021–2023; không phải kết quả mô hình"
    note = "Train 2021–2023; giữ nguyên Unknown. *: nhóm có dưới 30 mẫu. EDA không chứng minh quan hệ nhân quả."
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    counts = train.severity.value_counts().reindex(LABELS)
    bars = axes[0].bar(LABELS, counts, color=[COLORS[label] for label in LABELS])
    axes[0].bar_label(bars, labels=[f"{n:,}\n{n/len(train):.2%}" for n in counts], padding=5)
    axes[0].set(title="Phân bố ba nhãn", ylabel="Số vụ tai nạn", ylim=(0, counts.max()*1.2))
    axes[0].yaxis.set_major_formatter(COUNTS)
    style(axes[0])
    stacked(axes[1], grouped_counts(train, "year"), "Số vụ theo năm")
    figures.save(fig, "phanbonhanvanam.png", "Phân bố nhãn và năm trên Train", source, role,
                 "Nhận diện mất cân bằng và quy mô từng năm.",
                 f"Slight chiếm {counts['Slight']/len(train):.2%}; Fatal chiếm {counts['Fatal']/len(train):.2%}.",
                 2, main=True, word=True, note=note, legend=True)
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    fig, axes = plt.subplots(2, 3, figsize=(19, 10))
    for col, (name, order, title, labels) in enumerate([
        ("month", list(range(1,13)), "Tháng", None),
        ("hour", list(range(24)), "Giờ", None),
        ("day_of_week", days, "Ngày trong tuần", ["T2","T3","T4","T5","T6","T7","CN"]),
    ]):
        table = grouped_counts(train, name, order)
        stacked(axes[0,col], table, title+" — số vụ", labels=labels)
        stacked(axes[1,col], table, title+" — tỷ lệ nhãn", True, labels=labels)
    figures.save(fig, "phanbothoigian.png", "Tai nạn theo thời gian", source, role,
                 "Đối chiếu số lượng và cơ cấu nhãn theo tháng, giờ, ngày.",
                 "Số vụ và tỷ lệ Fatal trong từng nhóm là hai đại lượng khác nhau.", 2,
                 note=note+" Số phía trên cột tỷ lệ là n của nhóm.", legend=True)
    for filename, columns, titles, horizontal in [
        ("tocdophuongtien.png", ["speed_limit","number_of_vehicles"], ["Giới hạn tốc độ (mph)","Số phương tiện"], False),
        ("loaiduongvaanhsang.png", ["road_type","light"], ["Loại đường","Ánh sáng"], True),
        ("thoitietvabemat.png", ["weather","surface"], ["Thời tiết","Bề mặt đường"], True),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(18, 12 if horizontal else 10))
        for row, (column, title) in enumerate(zip(columns, titles)):
            table = grouped_counts(train, column)
            if horizontal:
                table = table.loc[table.sum(axis=1).sort_values(ascending=False).index]
            for col, normalize in enumerate([False, True]):
                stacked(axes[row,col], table, title+(" — tỷ lệ nhãn" if normalize else " — số vụ"), normalize, horizontal)
        figures.save(fig, filename, " / ".join(titles)+" trên Train", source, role,
                     "Phân biệt quy mô nhóm với tỷ lệ từng nhãn trong nhóm.",
                     "Nhóm hiếm được đánh dấu; không suy diễn tỷ lệ quan sát thành tác động nhân quả.",
                     2, word=column=="light", note=note, legend=True)


def importance(figures, area):
    mdi = pd.read_csv(area/"metrics/mdithuoctinh.csv")
    encoded = pd.read_csv(area/"metrics/mdimahoa.csv")
    grouped = encoded.groupby("original_feature").importance.sum()
    np.testing.assert_allclose(mdi.importance, grouped.reindex(mdi.original_feature), atol=1e-12)
    existing = area/"figures/mdithuoctinh.png"
    assert all(abs(value-300)<0.01 for value in Image.open(existing).info["dpi"])
    figures.register("../mdithuoctinh.png", "MDI Top 13 / Top 10 / Top 5 của cây thăm dò",
                     ["thucnghiemdecisiontree/metrics/mdimahoa.csv", "thucnghiemdecisiontree/metrics/mdithuoctinh.csv"],
                     "Cây thăm dò 13 thuộc tính, gini; Train", "Giải thích thứ hạng Feature Selection đã chốt.",
                     "Điểm Top 10/5 giữ nguyên MDI gốc, không chuẩn hóa lại.",5,True,True,True)
    permutation = pd.read_csv(area/"metrics/hoanvitonghop.csv")
    repeats = pd.read_csv(area/"metrics/hoanvitunglan.csv")
    assert permutation.n_repeats.eq(10).all() and len(repeats)==520
    for row in permutation.itertuples():
        values = repeats.loc[repeats.feature.eq(row.feature)&repeats.metric.eq(row.metric),"importance"]
        assert len(values)==10 and abs(values.mean()-row.importance_mean)<1e-12
        assert abs(values.std(ddof=0)-row.importance_std)<1e-12
    fig, axes = plt.subplots(1,3,figsize=(22,9))
    lower = min(0,float((permutation.importance_mean-permutation.importance_std).min()))
    upper = max(0,float((permutation.importance_mean+permutation.importance_std).max()))
    for ax,label in zip(axes,LABELS):
        q=permutation.loc[permutation.metric.eq(label.lower()+"_f1")].sort_values("importance_mean")
        assert len(q)==13
        ax.barh(q.feature,q.importance_mean,xerr=q.importance_std,color=COLORS[label],capsize=3)
        ax.axvline(0,color="#334155",lw=1)
        ax.set(title=label,xlabel="F1 gốc − F1 sau hoán vị (mean ± SD)",xlim=(lower-0.005,upper+0.005))
        style(ax,"x")
    figures.save(fig,"hoanvitheolop.png","Permutation Importance — cây thăm dò 13 thuộc tính",
                 ["thucnghiemdecisiontree/metrics/hoanvitunglan.csv","thucnghiemdecisiontree/metrics/hoanvitonghop.csv"],
                 "Cây thăm dò, gini; Validation 2024, 10 lần/thuộc tính",
                 "Đo thay đổi F1 từng lớp khi hoán vị nhóm trước OHE.",
                 "Giữ giá trị âm, mốc 0 và SD ddof=0; không phải importance của cây chính thức.",5,True,True,
                 note="10 lần hoán vị trên Validation; error bar = SD (ddof=0). Biến dẫn xuất có thể mất nhất quán khi hoán vị riêng.")
    official = pd.read_csv(area/"metrics/cautruccay/mdichinhthuc.csv")
    fig, axes = plt.subplots(1,2,figsize=(19,9),gridspec_kw={"width_ratios":[1,1.45]})
    for ax,level,title in zip(axes,["original","encoded"],["5 thuộc tính gốc","15 đặc trưng đầu ra"]):
        q=official.loc[official.level.eq(level)].sort_values("rank",ascending=False)
        names=q.original_feature if level=="original" else q.encoded_feature.map(feature_name)
        bars=ax.barh(names,q.importance,color=TEAL)
        ax.bar_label(bars,fmt="%.4f",padding=4,fontsize=9)
        ax.set(title=title,xlabel="MDI",xlim=(0,q.importance.max()*1.23))
        style(ax,"x")
    figures.save(fig,"mdichinhthuc.png","MDI — cây chính thức Top 5/C13, entropy",
                 ["thucnghiemdecisiontree/metrics/cautruccay/mdichinhthuc.csv"],"Cây chính thức; Train",
                 "Lượng giảm entropy có trọng số tổng hợp theo đặc trưng.",
                 "speed_limit có MDI cao nhất; light_Unknown không được dùng để chia.",8,True,True,
                 note="MDI tính từ cây chính thức; tổng bằng 1 trong mỗi cấp. Không dùng MDI cây thăm dò hoặc suy luận nhân quả.")
    q=official.loc[official.level.eq("original")].sort_values("split_count")
    fig,ax=plt.subplots(figsize=(10,5.5));bars=ax.barh(q.original_feature,q.split_count,color=TEAL)
    ax.bar_label(bars,padding=4);ax.set(xlabel="Số nút quyết định sử dụng thuộc tính",xlim=(0,q.split_count.max()*1.17));style(ax,"x")
    figures.save(fig,"solanchia.png","Số lần sử dụng thuộc tính — cây chính thức",
                 ["thucnghiemdecisiontree/metrics/cautruccay/mdichinhthuc.csv"],"Cây chính thức; Train",
                 "Phân biệt tần suất sử dụng với lượng giảm impurity.",
                 f"hour xuất hiện ở {int(q.loc[q.original_feature.eq('hour'),'split_count'].iloc[0])} nút nhưng không có MDI cao nhất.",8,
                 note="Số lần chia không đồng nghĩa MDI; tổng số lần bằng số nút quyết định.")


def experiments(figures, area):
    source=["thucnghiemdecisiontree/metrics/huanluyen/ketquathucnghiem.csv",
            "thucnghiemdecisiontree/metrics/huanluyen/sosanhphuongan.csv"]
    f=pd.read_csv(area/"metrics/huanluyen/ketquathucnghiem.csv",keep_default_na=False)
    best=pd.read_csv(area/"metrics/huanluyen/sosanhphuongan.csv")
    assert len(f)==126 and f.groupby("variant_id").size().eq(42).all()
    fig,axes=plt.subplots(1,2,figsize=(15,6))
    for ax,metrics in zip(axes,[["accuracy","macro_f1","weighted_f1"],["fatal_precision","fatal_recall","fatal_f1_score"]]):
        x=np.arange(3)
        for k,metric in enumerate(metrics):
            values=best["validation_"+metric]
            bars=ax.bar(x+(k-1)*0.23,values,width=0.22,label=metric.replace("_"," "),color=[BLUE,TEAL,"#9333ea"][k])
            ax.bar_label(bars,fmt="%.3f",padding=3,fontsize=9)
        ax.set_xticks(x,[f"{int(r.n_original_features)} thuộc tính\n{r.candidate_id}" for r in best.itertuples()])
        ax.set(ylabel="Chỉ số Validation",ylim=(0,0.75 if metrics[0]=="accuracy" else max(best.validation_fatal_recall)*1.4))
        ax.legend(frameon=False,fontsize=9);style(ax)
    figures.save(fig,"sosanhphuongan.png","So sánh ứng viên tốt nhất của ba tập thuộc tính",source,
                 "Ba ứng viên bước 7; Validation", "Đối chiếu chỉ số tổng thể và Fatal.",
                 "Top 5/C13 được chọn bằng Macro F1; Fatal Recall không cao nhất.",5,True,True,
                 note="Chọn Top 5/C13 theo Validation Macro F1 đầy đủ; không dùng Accuracy hoặc Fatal Recall để phá hòa.")
    fig,ax=plt.subplots(figsize=(17,6));configs=[f"C{i:02}" for i in range(1,43)];x=np.arange(42)
    for variant,color in zip(VARIANTS,VARIANT_COLORS):
        q=f.loc[f.variant_id.eq(variant)].set_index("candidate_id").loc[configs]
        ax.plot(x,q.validation_macro_f1,marker="o",ms=3,color=color,label=variant.replace("thuoc","")+" thuộc tính")
        winner=best.loc[best.variant_id.eq(variant)].iloc[0];index=configs.index(winner.candidate_id)
        ax.scatter(index,winner.validation_macro_f1,marker="*",s=210,color=color,edgecolor="white",zorder=5)
        offset=(5,20) if variant=="thuoc13" else (35,-40) if variant=="thuoc10" else (35,20)
        ax.annotate(f"Top {int(winner.n_original_features)}/{winner.candidate_id}",
                    (index,winner.validation_macro_f1),xytext=offset,textcoords="offset points",
                    color=color,fontsize=9,arrowprops=dict(arrowstyle="->",color=color,lw=.8))
    ax.set_xticks(x,configs,rotation=90);ax.set(ylabel="Validation Macro F1",xlabel="Cấu hình theo thứ tự thiết kế",ylim=(0,0.46));ax.legend(frameon=False);style(ax)
    figures.save(fig,"sosanhcauhinh.png","126 kết quả Validation: 42 cấu hình × 3 tập thuộc tính",source,
                 "126 ứng viên bước 7; Validation", "Theo dõi từng cấu hình rời rạc và ứng viên tốt nhất.",
                 "Dấu sao là ứng viên tốt nhất mỗi tập; C13/Top 5 được chọn.",5,True,True,
                 note="Các đường chỉ nối cấu hình rời rạc theo thứ tự thiết kế; không biểu diễn một tham số liên tục.")
    fig,axes=plt.subplots(3,3,figsize=(18,13),sharex=True)
    for i,variant in enumerate(VARIANTS):
        q=f.loc[f.variant_id.eq(variant)].head(21)
        reference=[json.loads(value) for value in q.parameters]
        structure_keys=[key for key in reference[0] if key not in ["criterion","class_weight"]]
        assert all(all(params[key]==reference[0][key] for key in structure_keys) for params in reference)
        weight_labels=[]
        for value in q.loc[q.criterion.eq("gini"),"parameters"]:
            weight=json.loads(value)["class_weight"]
            weight_labels.append("None" if weight is None else weight if isinstance(weight,str) else ":".join(str(weight[label]) for label in LABELS))
        entropy=q.loc[q.criterion.eq("entropy")].reset_index(drop=True)
        logloss=q.loc[q.criterion.eq("log_loss")].reset_index(drop=True)
        assert entropy.prediction_sha256.equals(logloss.prediction_sha256)
        for j,(metric,title) in enumerate([("macro_f1","Macro F1"),("fatal_recall","Fatal Recall"),("fatal_f1_score","Fatal F1")]):
            ax=axes[i,j]
            for criterion,color,marker,linestyle in [("gini",BLUE,"o","-"),("entropy",TEAL,"s","-"),("log_loss","#9333ea","x","--")]:
                subset=q.loc[q.criterion.eq(criterion)]
                ax.plot(range(7),subset["validation_"+metric],color=color,marker=marker,linestyle=linestyle,label=criterion)
            ax.set(title=f"{variant.replace('thuoc','')} thuộc tính — {title}",ylabel="Validation "+title,ylim=(0,0.75 if metric=="fatal_recall" else 0.46 if metric=="macro_f1" else 0.15))
            ax.set_xticks(range(7),weight_labels,rotation=35,ha="right")
            style(ax)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc="upper center",bbox_to_anchor=(0.5,0.95),frameon=False)
    figures.save(fig,"trongsolop.png","Ảnh hưởng Class Weight trong C01–C21",source,"C01–C21, ba tập thuộc tính; Validation",
                 "So sánh trọng số khi các tham số cấu trúc tham chiếu được giữ nguyên.",
                 "Entropy và log_loss trùng kết quả trong các cặp tương ứng; tăng trọng số Fatal không bảo đảm tăng Macro F1.",5,
                 note="Tỷ lệ trọng số theo Slight:Serious:Fatal. C01–C21 cùng max_depth/min_samples_split/min_samples_leaf/ccp_alpha.")
    top=pd.read_csv(area/"metrics/huanluyen/top10tongthe.csv").sort_values("rank")
    fig,ax=plt.subplots(figsize=(12,7));names=[f"#{r.rank}  Top {int(r.n_original_features)} / {r.candidate_id}" for r in top.itertuples()]
    bars=ax.barh(names,top.validation_macro_f1,color=[TEAL if i==0 else "#94a3b8" for i in range(len(top))]);ax.invert_yaxis()
    ax.bar_label(bars,fmt="%.9f",padding=4,fontsize=9);ax.set(xlabel="Validation Macro F1",xlim=(0,top.validation_macro_f1.max()*1.3));style(ax,"x")
    figures.save(fig,"top10cauhinh.png","Top 10 cấu hình theo Validation Macro F1",source+["thucnghiemdecisiontree/metrics/huanluyen/top10tongthe.csv"],
                 "Ứng viên bước 7; Validation", "Giữ thứ tự phá hòa đã chốt.",
                 "C13/Top 5 đứng trước C20/Top 5 khi bằng điểm.",5,
                 note="Sắp xếp bằng số liệu chưa làm tròn; bằng điểm giữ lượt xuất hiện trước. Trục bắt đầu từ 0.")


def evaluation(figures, area):
    prefix="thucnghiemdecisiontree/metrics/danhgia/"
    total=pd.read_csv(area/"metrics/danhgia/tonghopchiso.csv").set_index("split").loc[SPLITS]
    fig,axes=plt.subplots(1,2,figsize=(13,5.5));x=np.arange(3)
    bars=axes[0].bar(SPLIT_NAMES,total.accuracy,color=TEAL);axes[0].bar_label(bars,fmt="%.6f",padding=4)
    axes[0].set(title="Accuracy",ylabel="Tỷ lệ dự đoán đúng",ylim=(0,1));style(axes[0])
    for i,(metric,color) in enumerate([("macro_f1",BLUE),("weighted_f1",TEAL)]):
        bars=axes[1].bar(x+(i-0.5)*0.3,total[metric],width=0.28,label=metric.replace("_"," "),color=color)
        axes[1].bar_label(bars,fmt="%.4f",padding=4,fontsize=9)
    axes[1].set_xticks(x,SPLIT_NAMES);axes[1].set(title="Macro F1 và Weighted F1",ylabel="F1",ylim=(0,1));axes[1].legend(frameon=False);style(axes[1])
    figures.save(fig,"accuracycot.png","Đánh giá cây chính thức Top 5/C13",[prefix+"tonghopchiso.csv"],"Cây chính thức; Train/Validation/Test",
                 "So sánh Accuracy và F1 trên ba tập thời gian.","Weighted F1 cao hơn Macro F1; không thay thế phân tích Fatal.",7,True,True,
                 note="Chỉ một mô hình đã cố định; toàn bộ chỉ số lấy từ bước 9, không chạy lại inference.")
    fig,ax=plt.subplots(figsize=(9,5));ax.plot(SPLIT_NAMES,total.accuracy,color=TEAL,marker="o",lw=2)
    for i,value in enumerate(total.accuracy):ax.annotate(f"{value:.6f}",(i,value),xytext=(0,10),textcoords="offset points",ha="center")
    ax.set(ylabel="Accuracy",ylim=(0,1));style(ax)
    figures.save(fig,"accuracyduong.png","Accuracy qua Train, Validation và Test",[prefix+"tonghopchiso.csv"],"Cây chính thức; Train/Validation/Test",
                 "Dạng đường theo yêu cầu, bổ sung cho dạng cột.","Accuracy giảm từ Train sang Test; không suy ra nguyên nhân chỉ từ đường nối.",7,
                 note="Ba tập dữ liệu rời rạc; đường nối không phải diễn biến dự báo theo thời gian.")
    cm=pd.read_csv(area/"metrics/danhgia/matrannhamlan.csv")
    norm=pd.read_csv(area/"metrics/danhgia/matrannhamlanchuanhoa.csv")
    def draw_cm(ax,split):
        matrix=cm.loc[cm.split.eq(split)].set_index("actual_label").loc[LABELS,LABELS].to_numpy()
        percent=norm.loc[norm.split.eq(split)].set_index("actual_label").loc[LABELS,LABELS].to_numpy()
        np.testing.assert_allclose(matrix/matrix.sum(axis=1)[:,None],percent,atol=1e-12)
        ax.imshow(percent,vmin=0,vmax=1,cmap="Blues")
        for i in range(3):
            for k in range(3):ax.text(k,i,f"{matrix[i,k]:,}\n({percent[i,k]:.2%})",ha="center",va="center",color="white" if percent[i,k]>0.5 else "#0f172a",fontsize=13)
        ax.set(xticks=range(3),yticks=range(3),xticklabels=LABELS,yticklabels=LABELS,xlabel="Nhãn dự đoán",ylabel="Nhãn thực tế",title=split.capitalize())
        for tick,label in zip(ax.get_xticklabels(),LABELS):tick.set_color(COLORS[label])
        for tick,label in zip(ax.get_yticklabels(),LABELS):tick.set_color(COLORS[label])
    for filename,splits,main in [("matrannhamlantrainvalidation.png",["train","validation"],False),("matrannhamlantest.png",["test"],True)]:
        fig,axes=plt.subplots(1,len(splits),figsize=(7*len(splits),6.5),squeeze=False)
        for ax,split in zip(axes[0],splits):draw_cm(ax,split)
        figures.save(fig,filename,"Confusion Matrix — cây chính thức Top 5/C13",[prefix+"matrannhamlan.csv",prefix+"matrannhamlanchuanhoa.csv"],
                     "Cây chính thức; "+"/".join(splits),"Mỗi ô ghi số lượng và tỷ lệ chuẩn hóa theo hàng.",
                     "Fatal thường bị nhầm thành Serious; màu nền biểu diễn tỷ lệ trong hàng.",7 if main else 6,main,main,
                     note="Hàng = nhãn thực tế; cột = nhãn dự đoán. Trong ngoặc: tỷ lệ theo hàng; màu nền chung thang 0–100%.")
    by_class=pd.read_csv(area/"metrics/danhgia/chisotheolop.csv")
    fig,axes=plt.subplots(1,3,figsize=(17,6),sharey=True)
    for ax,split in zip(axes,SPLITS):
        q=by_class.loc[by_class.split.eq(split)].set_index("label").loc[LABELS]
        for i,label in enumerate(LABELS):
            values=q.loc[label,["precision","recall","f1_score"]].to_numpy(dtype=float)
            bars=ax.bar(np.arange(3)+(i-1)*0.24,values,width=0.22,color=COLORS[label],label=label)
            ax.bar_label(bars,fmt="%.3f",padding=3,fontsize=8)
        ax.set(xticks=range(3),xticklabels=["Precision","Recall","F1"],title=split.capitalize(),ylim=(0,1),ylabel="Chỉ số");style(ax)
    figures.save(fig,"chisotheolop.png","Precision, Recall và F1 của từng nhãn",[prefix+"chisotheolop.csv"],"Cây chính thức; Train/Validation/Test",
                 "Đánh giá riêng từng lớp, không che khuất Fatal bởi trung bình có trọng số.",
                 "Fatal có Precision và Recall thấp trên cả ba tập.",7,True,True,legend=True,
                 note="Màu lớp cố định trên toàn bộ bộ hình; các chỉ số lấy nguyên từ kết quả bước 9.")
    comparison=pd.read_csv(area/"metrics/danhgia/thuctevadudoan.csv").set_index("label").loc[LABELS]
    predictions=pd.read_csv(area/"metrics/danhgia/dudoantest.csv",dtype={"collision_id":"string"})
    assert not predictions.collision_id.duplicated().any() and predictions.collision_id.notna().all()
    for label in LABELS:
        assert int(predictions.severity_actual.eq(label).sum())==comparison.loc[label,"actual_count"]
        assert int(predictions.severity_predicted.eq(label).sum())==comparison.loc[label,"predicted_count"]
    fig,ax=plt.subplots(figsize=(11,6));x=np.arange(3)
    for i,(column,hatch,alpha) in enumerate([("actual_count","",0.45),("predicted_count","//",1)]):
        bars=ax.bar(x+(i-0.5)*0.32,comparison[column],width=0.3,color=[COLORS[label] for label in LABELS],alpha=alpha,hatch=hatch)
        ax.bar_label(bars,fmt="%.0f",padding=4)
    ax.set(xticks=x,xticklabels=LABELS,ylabel="Số vụ tai nạn",ylim=(0,comparison.to_numpy()[:,:2].max()*1.2));ax.yaxis.set_major_formatter(COUNTS);style(ax)
    ax.legend(handles=[Patch(facecolor=GRAY,alpha=.45,label="Thực tế"),Patch(facecolor=GRAY,hatch="//",label="Dự đoán")],frameon=False)
    figures.save(fig,"thuctevadudoan.png","Số lượng thực tế và dự đoán trên Test 2025",[prefix+"thuctevadudoan.csv",prefix+"dudoantest.csv"],
                 "Cây chính thức; Test 2025", "So sánh phân bố nhãn thật và nhãn dự đoán.",
                 "Dự đoán thừa Serious/Fatal và thiếu Slight; tổng lượng không phản ánh số mẫu đúng.",7,True,True,
                 note="Tổng hợp các vụ đã quan sát, không phải dự báo số tai nạn tương lai.")
    monthly=pd.read_csv(area/"metrics/danhgia/thuctevadudoantheothang.csv")
    assert int(monthly.actual_count.sum())==int(monthly.predicted_count.sum())==len(predictions)
    fig,axes=plt.subplots(3,1,figsize=(12,11),sharex=True)
    for ax,label in zip(axes,LABELS):
        q=monthly.loc[monthly.label.eq(label)].sort_values("month")
        assert q.month.tolist()==list(range(1,13))
        actual=predictions.groupby("month").severity_actual.apply(lambda x:int(x.eq(label).sum()))
        inferred=predictions.groupby("month").severity_predicted.apply(lambda x:int(x.eq(label).sum()))
        np.testing.assert_array_equal(q.actual_count,actual);np.testing.assert_array_equal(q.predicted_count,inferred)
        ax.plot(q.month,q.actual_count,color=COLORS[label],marker="o",label="Thực tế")
        ax.plot(q.month,q.predicted_count,color=COLORS[label],marker="s",ls="--",label="Dự đoán")
        ax.set(title=label,ylabel="Số vụ",ylim=(0,max(q.actual_count.max(),q.predicted_count.max())*1.2));ax.legend(frameon=False,ncol=2);style(ax)
    axes[-1].set(xticks=range(1,13),xlabel="Tháng năm 2025")
    figures.save(fig,"thuctevadudoantheothang.png","Thực tế và dự đoán theo tháng — Test 2025",[prefix+"thuctevadudoantheothang.csv",prefix+"dudoantest.csv"],
                 "Cây chính thức; Test 2025", "Đối chiếu ba nhãn trên thang Y riêng cho từng lớp.",
                 "Cả 12 tháng đều dự đoán Fatal nhiều hơn số Fatal thực tế.",7,True,True,
                 note="Tổng hợp phân loại các vụ đã quan sát; không phải dự báo tai nạn tương lai. Mỗi panel dùng thang Y riêng.")
    fatal=pd.read_csv(area/"metrics/danhgia/phantichfatal.csv").set_index("split").loc["test"]
    fig,axes=plt.subplots(1,2,figsize=(16,7),gridspec_kw={"width_ratios":[1.2,1]})
    columns=["actual_fatal","predicted_fatal","true_positive","fatal_as_serious","fatal_as_slight","false_positive","false_negative"]
    names=["Fatal thực tế","Dự đoán Fatal","Fatal nhận đúng (TP)","Fatal nhầm Serious","Fatal nhầm Slight","Không Fatal bị dự đoán Fatal (FP)","Fatal bị bỏ sót (FN)"]
    bars=axes[0].barh(names,fatal[columns].to_numpy(dtype=int),color=[COLORS['Fatal']]*3+[COLORS['Serious'],COLORS['Slight'],GRAY,GRAY]);axes[0].invert_yaxis();axes[0].bar_label(bars,padding=4)
    axes[0].set(xlabel="Số vụ",xlim=(0,fatal.predicted_fatal*1.2));style(axes[0],"x")
    for i,(metric,denominator,wrong) in enumerate([("Precision",fatal.predicted_fatal,fatal.false_positive),("Recall",fatal.actual_fatal,fatal.false_negative)]):
        good=fatal.true_positive/denominator
        axes[1].barh(i,good,color=COLORS['Fatal']);axes[1].barh(i,1-good,left=good,color="#cbd5e1")
        axes[1].text(.01,i+.47,f"{metric} = {good:.2%}",ha="left",va="center",color=COLORS['Fatal'],fontsize=10)
        axes[1].text(good+(1-good)/2,i,f"{'FP' if metric=='Precision' else 'FN'}: {int(wrong):,}",ha="center",va="center")
    axes[1].set(yticks=[0,1],yticklabels=[f"Precision\nTP / dự đoán Fatal\nn={int(fatal.predicted_fatal):,}",f"Recall\nTP / Fatal thực tế\nn={int(fatal.actual_fatal):,}"],xlim=(0,1),ylim=(-.7,2.2),xlabel="Tỷ lệ trong mẫu số tương ứng")
    axes[1].xaxis.set_major_formatter(PercentFormatter(1));style(axes[1],"x")
    axes[1].text(.5,1.9,f"Tỷ lệ bỏ sót Fatal: {fatal.missed_fatal_rate:.2%}",ha="center",fontsize=13,fontweight="bold",color=COLORS['Fatal'])
    figures.save(fig,"phantichfatal.png","Fatal trên Test: cảnh báo sai và bỏ sót",[prefix+"phantichfatal.csv"],"Cây chính thức; Test 2025",
                 "Phân biệt TP/FP/FN và mẫu số Precision/Recall.",
                 f"Bỏ sót {int(fatal.false_negative):,}/{int(fatal.actual_fatal):,} Fatal ({fatal.missed_fatal_rate:.2%}); không thay đổi mô hình sau Test.",9,True,True,
                 note="Các thanh số lượng có giao nhau về ý nghĩa, không cộng chúng thành tổng. Xác suất cây có trọng số lớp chưa hiệu chỉnh.")


def node_rule(row):
    if row.is_leaf:
        return "Lá thực tế"
    return f"{feature_name(row.encoded_feature)} ≤ {row.threshold:g}"


def node_box(ax,xy,text,label,fontsize=10):
    color=np.array(to_rgb(COLORS[label]));tint=tuple(color*0.08+0.92)
    return ax.text(*xy,text,ha="center",va="center",fontsize=fontsize,
                   bbox=dict(boxstyle="round,pad=0.45",facecolor=tint,edgecolor=COLORS[label],linewidth=1.2))


def structure(figures,area):
    prefix="thucnghiemdecisiontree/metrics/cautruccay/"
    info=json.loads((area/"metrics/cautruccay/thongtincay.json").read_text(encoding="utf-8"))
    nodes=pd.read_csv(area/"metrics/cautruccay/danhsachnut.csv").set_index("node_id",drop=False)
    assert len(nodes)==info['structure']['nodes']
    fig,ax=plt.subplots(figsize=(26,14));ax.set(xlim=(-.03,1.03),ylim=(-.05,1.06));ax.axis("off")
    positions={}
    def position(node,depth,low,high):
        positions[node]=((low+high)/2,1-depth*.29)
        if depth<3:
            row=nodes.loc[node];position(int(row.left_child),depth+1,low,(low+high)/2);position(int(row.right_child),depth+1,(low+high)/2,high)
    position(0,0,0,1)
    for node,(x,y) in positions.items():
        row=nodes.loc[node]
        if row.depth<3:
            for child,truth in [(int(row.left_child),"True"),(int(row.right_child),"False")]:
                xx,yy=positions[child];ax.annotate("",xy=(xx,yy+.075),xytext=(x,y-.075),arrowprops=dict(arrowstyle="->",color=GRAY,lw=1.3))
                ax.text((x+xx)/2,(y+yy)/2,truth,ha="center",fontsize=10,color=GRAY,bbox=dict(facecolor="white",edgecolor="none",pad=1))
        weighted=" / ".join(str(int(row['weighted_'+label.lower()])) for label in LABELS)
        rule=wrap(node_rule(row),27)
        text=f"Nút {node} | Entropy={row.entropy:.4f}\n{rule}\nSamples={int(row.n_samples):,}\nW={int(row.weighted_n_samples):,}\nw(S/Se/F)={weighted}\nDự đoán: {row.predicted_label}"
        if row.depth==3:text+="\n… tiếp tục ở mức 4"
        node_box(ax,(x,y),text,row.predicted_label,fontsize=10 if row.depth==3 else 11)
    figures.save(fig,"cayquyetdinh.png","Cây chính thức Top 5/C13 — mức 0 đến mức 3",[prefix+"danhsachnut.csv"],"Cây chính thức, entropy; Train",
                 "Hiển thị 15 nút đầu, thuộc tính/ngưỡng và phân bố có trọng số.",
                 "Các nút mức 3 được rút gọn khi hiển thị, không phải lá thực tế.",8,True,True,
                 note="S/Se/F = Slight/Serious/Fatal. Samples là số mẫu thô; W là tổng trọng số. Màu viền = lớp dự đoán. True: ≤; False: >.")
    root=nodes.loc[0];children=[int(root.left_child),int(root.right_child)];calc=info['root_calculation']
    fig,ax=plt.subplots(figsize=(13,8));ax.axis("off");ax.set(xlim=(0,1),ylim=(0,1))
    for node,xy in [(0,(.5,.79)),(children[0],(.24,.37)),(children[1],(.76,.37))]:
        row=nodes.loc[node]
        text=f"Nút {node}: {wrap(node_rule(row),38)}\nSamples={int(row.n_samples):,} | W={int(row.weighted_n_samples):,}\nEntropy={row.entropy:.12f}\n"
        text+="S/Se/F thô: "+" / ".join(str(int(row['raw_'+label.lower()])) for label in LABELS)+"\n"
        text+="S/Se/F có trọng số: "+" / ".join(str(int(row['weighted_'+label.lower()])) for label in LABELS)
        node_box(ax,xy,text,row.predicted_label,11)
    for xy,truth in [((.24,.52),"True (≤35)"),((.76,.52),"False (>35)")]:
        ax.annotate("",xy=xy,xytext=(.5,.66),arrowprops=dict(arrowstyle="->",color=GRAY))
        ax.text(xy[0],.61,truth,ha="center")
    ax.text(.5,.075,f"Entropy sau chia có trọng số = {calc['entropy_after']:.12f}\nInformation Gain = {calc['information_gain']:.12f}\nTại gốc: mức giảm impurity toàn cây = Information Gain",ha="center",fontsize=12)
    figures.save(fig,"nutgoc.png","Phép chia gốc: speed_limit ≤ 35",[prefix+"thongtincay.json",prefix+"danhsachnut.csv"],"Cây chính thức, entropy; Train",
                 "Tái dựng Shannon Entropy bằng trọng số lớp 1:3:15.","Trung bình entropy hai con có trọng số thấp hơn entropy gốc.",8,True,True,
                 note="Samples ≠ W. Entropy được tính từ phân bố lớp có trọng số; không dùng Gini để giải thích phép chia.")
    candidates=pd.read_csv(area/"metrics/cautruccay/ungviennutgoc.csv")
    summary=pd.read_csv(area/"metrics/cautruccay/tonghopungvien.csv");summary=summary.loc[summary.node_id.eq(0)]
    top=candidates.loc[candidates.valid].sort_values("report_rank").head(10)
    fig,axes=plt.subplots(1,3,figsize=(25,10),gridspec_kw={"width_ratios":[1.3,1,1.5]})
    names=[wrap(f"{feature_name(r.encoded_feature)} ≤ {r.threshold:g}",31) for r in top.itertuples()]
    bars=axes[0].barh(names,top.information_gain,color=[TEAL]+["#94a3b8"]*(len(top)-1));axes[0].invert_yaxis();axes[0].bar_label(bars,fmt="%.5f",padding=3,fontsize=8);axes[0].set(title="Top 10 phép chia hợp lệ",xlabel="Information Gain",xlim=(0,top.information_gain.max()*1.25));style(axes[0],"x")
    q=candidates.loc[candidates.original_feature.eq("speed_limit")].sort_values("threshold")
    axes[1].plot(q.threshold,q.information_gain,color=TEAL,marker="o");chosen=q.loc[q.actual_tree_split].iloc[0]
    axes[1].scatter(chosen.threshold,chosen.information_gain,marker="*",s=220,color=TEAL,zorder=4);axes[1].set(title="Mọi ngưỡng speed_limit",xlabel="Ngưỡng (mph)",ylabel="Information Gain",xticks=q.threshold,ylim=(0,q.information_gain.max()*1.2));style(axes[1])
    best=summary.sort_values("best_information_gain",ascending=False,na_position="last")
    y=np.arange(len(best));axes[2].barh(y,best.best_information_gain,color=[TEAL if name=="speed_limit" else "#94a3b8" for name in best.original_feature]);axes[2].set_yticks(y,[wrap(feature_name(v),34) for v in best.encoded_feature]);axes[2].invert_yaxis();axes[2].set(title="Tốt nhất của từng đặc trưng",xlabel="Information Gain",xlim=(0,top.information_gain.max()*1.2));style(axes[2],"x")
    for i,row in enumerate(best.itertuples()):
        if pd.isna(row.best_information_gain):axes[2].text(.001,i,"Không có ngưỡng hợp lệ",va="center",fontsize=8,color=GRAY)
    axes[2].set_ylim(len(best)-.5,-.5)
    figures.save(fig,"informationgain.png","Information Gain tại nút gốc",[prefix+"ungviennutgoc.csv",prefix+"tonghopungvien.csv"],"Cây chính thức; Train tại gốc",
                 "Đối chiếu ngưỡng chọn với các ứng viên tái dựng.","speed_limit ≤ 35 xếp hạng 1 trong các ngưỡng hợp lệ.",8,True,True,
                 note=f"{len(candidates)} ngưỡng tái dựng: {int(candidates.valid.sum())} hợp lệ, {int((~candidates.valid).sum())} bị loại. Không phải số lần đánh giá nội bộ được log của Scikit-learn.")
    depth=pd.read_csv(area/"metrics/cautruccay/phanbonutladepth.csv")
    fig,axes=plt.subplots(1,3,figsize=(17,5.5))
    axes[0].bar(depth.depth,depth.decision_count,label="Nút quyết định",color=TEAL);axes[0].bar(depth.depth,depth.leaf_count,bottom=depth.decision_count,label="Nút lá",color="#94a3b8");axes[0].set(title="Nút theo độ sâu",xlabel="Độ sâu",ylabel="Số nút",xticks=depth.depth);axes[0].legend(frameon=False);style(axes[0])
    counts=info['structure']['leaves_by_prediction'];bars=axes[1].bar(LABELS,[counts[label] for label in LABELS],color=[COLORS[label] for label in LABELS]);axes[1].bar_label(bars,padding=4);axes[1].set(title="Lá theo lớp dự đoán",ylabel="Số lá",ylim=(0,max(counts.values())*1.2));style(axes[1])
    purity=info['leaf_analysis'];values=[purity['pure_leaves'],purity['mixed_leaves']];bars=axes[2].bar(["Thuần nhất","Chưa thuần nhất"],values,color=[TEAL,"#94a3b8"]);axes[2].bar_label(bars,padding=4);axes[2].set(title="Độ thuần nhất tại lá",ylabel="Số lá",ylim=(0,max(values)*1.2));style(axes[2])
    figures.save(fig,"phanbonut.png","Phân bố cấu trúc cây chính thức",[prefix+"phanbonutladepth.csv",prefix+"thongtincay.json"],"Cây chính thức; Train",
                 "Đối chiếu độ sâu, nhãn tại lá và độ thuần nhất.","Phần lớn lá chưa thuần nhất; không cộng các điều kiện dừng chồng lấp.",8,
                 note="Các nhóm trong từng panel là riêng biệt. Các điều kiện dừng có thể chồng lấp và không được cộng thành tổng lá.")
    paths=pd.read_csv(area/"metrics/cautruccay/duongdidudoan.csv")
    for case in info['representative_cases']:
        q=paths.loc[paths.case_id.eq(case['case_id'])].sort_values("step")
        fig,ax=plt.subplots(figsize=(9,17));ax.axis("off");ax.set(xlim=(0,1),ylim=(-.03,1.03))
        positions=np.linspace(.98,.09,len(q))
        for i,row in enumerate(q.itertuples()):
            node=nodes.loc[int(row.node_id)]
            text=f"Nút {int(row.node_id)} | Entropy={row.entropy:.6f}\n"
            if i<len(q)-1:
                text+=wrap(f"{feature_name(row.encoded_feature)} {row.operator} {row.threshold:g}",48)
                text+=f"\nGiá trị mẫu: {row.sample_feature_value:g} → {'Trái (True)' if row.branch=='left' else 'Phải (False)'}"
            else:
                text+=f"Lá thực tế → dự đoán {case['predicted_label']}\n"
                text+=" | ".join(f"{label}: {case['probabilities'][label]:.6f}" for label in LABELS)
            node_box(ax,(.5,positions[i]),text,node.predicted_label,10.5)
            if i<len(q)-1:ax.annotate("",xy=(.5,positions[i+1]+.035),xytext=(.5,positions[i]-.036),arrowprops=dict(arrowstyle="->",color=GRAY,lw=1.2))
        label=case['predicted_label'];note="Xác suất từ cây có trọng số lớp, chưa hiệu chỉnh; không phải xác suất nguy cơ đã được kiểm chứng."
        if len(set(case['probabilities'].values()))<3:note="Fatal và Serious bằng xác suất tại lá; Fatal đứng trước trong classes_ nên được chọn.\n"+note
        figures.save(fig,"duongdi"+label.lower()+".png",f"Đường đi dự đoán {label}\ncollision_id={case['collision_id']} | Thực tế: {case['actual_label']}",
                     [prefix+"duongdidudoan.csv",prefix+"thongtincay.json"],"Cây chính thức; một mẫu Train thực tế",
                     "Theo dõi từng điều kiện từ gốc tới lá và quy tắc chọn lớp.",
                     "Lá 21 có Fatal/Serious bằng xác suất." if label=="Fatal" else "Đường đi và xác suất đã được kiểm tra ở bước 10.",8,
                     word=label=="Fatal",note=note)


def catalogue(figures, model_hash, source_hashes):
    lines=["# Danh sách biểu đồ Decision Tree — bước 11", "",
           "Mô hình chính thức: Top 5/C13, entropy. Chỉ dùng kết quả thực nghiệm mới; không huấn luyện, không inference lại Test.","",
           "Màu lớp cố định: Slight `#2563eb`, Serious `#d97706`, Fatal `#dc2626`. PNG 300 DPI, nền trắng. EDA chỉ dùng Train.","",
           "Các số liệu trên hình được làm tròn để đọc; CSV/JSON nguồn giữ số liệu đầy đủ. Xác suất cây có trọng số lớp chưa hiệu chỉnh.","",
           "Test 2025 đã từng được sử dụng trong thực nghiệm cũ của dự án, không phải tập hoàn toàn chưa từng được xem xét.","",
           "| STT | Biểu đồ / đường dẫn | Phân loại | Đưa vào Word | Mục Notebook |", "|---:|---|---|---|---|"]
    for i,entry in enumerate(figures.entries,1):
        lines.append(f"| {i} | [{entry['title']}]({entry['name']}) | {'Chính' if entry['main'] else 'Bổ sung phục vụ bảo vệ'} | {'Ưu tiên' if entry['word'] else 'Tùy dung lượng'} | {entry['section']} |")
    for i,entry in enumerate(figures.entries,1):
        path=(AREA/"figures/mdithuoctinh.png") if entry['reused'] else figures.output/entry['name']
        image=Image.open(path);assert all(abs(value-300)<.01 for value in image.info['dpi'])
        lines.extend(["",f"**{i}. {entry['title']}**", "",
                      f"- Đường dẫn: [{entry['name']}]({entry['name']}). {'Tái sử dụng nguyên ảnh bước 5.' if entry['reused'] else 'Ảnh mới bước 11.'}",
                      "- Nguồn: "+", ".join(f"[{name}]({Path('../../').joinpath(Path(name).relative_to('thucnghiemdecisiontree')).as_posix()})" if name.startswith('thucnghiemdecisiontree/') else f"[{name}](../../../{name})" for name in entry['sources'])+".",
                      f"- Mô hình / dữ liệu: {entry['role']}.",f"- Ý nghĩa: {entry['meaning']}",
                      f"- Nhận xét chính: {entry['finding']}",
                      f"- Mức độ cần thiết: {'Chính trong Notebook' if entry['main'] else 'Bổ sung phục vụ bảo vệ'}; {'ưu tiên Word' if entry['word'] else 'Word tùy dung lượng'}.",
                      f"- Mục Notebook: **{entry['section']}**.",
                      f"- Kích thước: {image.width} × {image.height} pixel; DPI={image.info['dpi'][0]:.3f}; SHA256={digest(path)}."])
    lines.extend(["","**Phạm vi, lựa chọn và giới hạn**","",
                  "- Tái sử dụng MDI thăm dò Top 13/10/5 đạt chất lượng; không sao chép ảnh vào thư mục mới.",
                  "- Xuất lại permutation từ CSV vì ảnh cũ chưa ghi rõ cây thăm dò ngay trên hình; giữ nguyên ảnh cũ.",
                  "- Ghép các nội dung EDA và các ma trận Train/Validation để tránh nhiều ảnh trùng chức năng.",
                  "- Accuracy dạng đường là ảnh bổ sung theo yêu cầu; dạng cột ghép F1 là ảnh chính.",
                  "- Không tạo heatmap importance, cây toàn bộ 1165 nút, importance của biến ngoài mô hình chính thức, hoặc biểu đồ Baseline/model cũ.",
                  "- Các hình nhiều panel (importance, class weight, Information Gain và cây mức 0–3) phù hợp trang ngang hoặc xem phóng to; ba đường đi phù hợp phụ lục.",
                  "- EDA giữ nguyên Unknown, không suy luận quan hệ nhân quả; nhóm n<30 được đánh dấu *.",
                  "- Các đường C01–C42 nối các cấu hình rời rạc; không chứng minh ảnh hưởng độc lập của tham số thay đổi đồng thời.",
                  "- 56 là số ngưỡng tái dựng tại gốc, không phải log số lần đánh giá nội bộ của Scikit-learn.",
                  "- Không sửa Notebook; vị trí đề xuất dùng đúng chín tiêu đề của random_forest.ipynb.","",
                  f"Model SHA256 trước/sau: `{model_hash}`.","",
                  "**Hash nguồn số liệu được kiểm tra**",""])
    lines.extend(f"- `{path}`: `{value}`" for path,value in sorted(source_hashes.items()))
    with (figures.output/"danhsachbieudo.md").open("x",encoding="utf-8") as stream:stream.write("\n".join(lines)+"\n")


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--thumuc",type=Path,default=FINAL);args=parser.parse_args()
    output=args.thumuc.resolve()
    if output.exists():raise FileExistsError(f"Không ghi đè thư mục đã tồn tại: {output}")
    source_paths=list((AREA/"metrics").rglob("*.csv"))+list((AREA/"metrics").rglob("*.json"))
    source_paths.extend([ROOT/"data/processed/huanluyen.csv",AREA/"models/cayquyetdinh.joblib",AREA/"models/cayquyetdinh.json",ROOT/"notebooks/random_forest.ipynb"])
    source_hashes={path.relative_to(ROOT).as_posix():digest(path) for path in source_paths}
    metadata=json.loads((AREA/"models/cayquyetdinh.json").read_text(encoding="utf-8"))
    model_path=AREA/"models/cayquyetdinh.joblib";model_hash=digest(model_path);assert model_hash==metadata['model_sha256']
    model=joblib.load(model_path);classifier=model.named_steps['classifier'];assert classifier.get_params()==metadata['classifier_parameters']
    assert classifier.criterion=='entropy' and classifier.tree_.node_count==metadata['tree']['node_count']
    assert list(classifier.classes_)==metadata['classifier_class_order']
    notebook=json.loads((ROOT/"notebooks/random_forest.ipynb").read_text(encoding="utf-8"))
    headings=[line[3:] for cell in notebook['cells'] if cell['cell_type']=='markdown' for line in ''.join(cell['source']).splitlines() if line.startswith('## ')]
    assert len(headings)==9
    train=pd.read_csv(ROOT/"data/processed/huanluyen.csv",dtype={"collision_id":"string"})
    assert train.shape==(metadata['datasets']['train']['rows'],18) and train.year.between(2021,2023).all()
    output.mkdir(parents=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.titlesize":12,
                         "axes.labelsize":11,"figure.facecolor":"white","axes.facecolor":"white",
                         "savefig.facecolor":"white","axes.unicode_minus":True})
    figures=Figures(output,headings)
    eda(figures,train);importance(figures,AREA);experiments(figures,AREA);evaluation(figures,AREA);structure(figures,AREA)
    assert digest(model_path)==model_hash
    for path,value in source_hashes.items():assert digest(ROOT/path)==value,path
    catalogue(figures,model_hash,source_hashes)
    print("COMPLETE",json.dumps(dict(new_png=sum(not entry['reused'] for entry in figures.entries),reused_png=sum(entry['reused'] for entry in figures.entries),catalogue_entries=len(figures.entries),model_unchanged=True,test_inference=False),ensure_ascii=False))


if __name__=="__main__":
    main()
