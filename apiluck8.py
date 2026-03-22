from flask import Flask, jsonify
import requests
import time
import threading
import math
from collections import defaultdict

app = Flask(__name__)

last_result = {}
history     = []    # "Tài" / "Xỉu" – không giới hạn
history_pt  = []    # tổng điểm thực – không giới hạn

# =================================================
# AI ENGINE – 5 MÔ HÌNH
# =================================================

_t1 = defaultdict(lambda: {"Tài": 0, "Xỉu": 0})
_t2 = defaultdict(lambda: {"Tài": 0, "Xỉu": 0})
_t3 = defaultdict(lambda: {"Tài": 0, "Xỉu": 0})
_ng = defaultdict(lambda: {"Tài": 0, "Xỉu": 0})
_sd = {"Tài": defaultdict(int), "Xỉu": defaultdict(int)}

_acc  = {k: {"ok": 0, "n": 0} for k in ("m1","m2","m3","ng","sk","pt")}
_prev = {}   # dự đoán từng mô hình phiên trước


# ── Markov bậc 1, 2, 3 ──────────────────────────────────
def _train_markov():
    for d in _t1.values(): d.update({"Tài":0,"Xỉu":0})
    for d in _t2.values(): d.update({"Tài":0,"Xỉu":0})
    for d in _t3.values(): d.update({"Tài":0,"Xỉu":0})
    h = history
    for i in range(len(h)-1):
        _t1[h[i]][h[i+1]] += 1
    for i in range(len(h)-2):
        _t2[h[i]+"|"+h[i+1]][h[i+2]] += 1
    for i in range(len(h)-3):
        _t3[h[i]+"|"+h[i+1]+"|"+h[i+2]][h[i+3]] += 1

def _sc_markov():
    s1={"Tài":0.0,"Xỉu":0.0}
    s2={"Tài":0.0,"Xỉu":0.0}
    s3={"Tài":0.0,"Xỉu":0.0}
    h=history
    if len(h)>=1:
        d=_t1[h[-1]]; t=d["Tài"]+d["Xỉu"]
        if t: s1["Tài"]=d["Tài"]/t; s1["Xỉu"]=d["Xỉu"]/t
    if len(h)>=2:
        d=_t2.get(h[-2]+"|"+h[-1],{"Tài":0,"Xỉu":0}); t=d["Tài"]+d["Xỉu"]
        if t: s2["Tài"]=d["Tài"]/t; s2["Xỉu"]=d["Xỉu"]/t
    if len(h)>=3:
        d=_t3.get(h[-3]+"|"+h[-2]+"|"+h[-1],{"Tài":0,"Xỉu":0}); t=d["Tài"]+d["Xỉu"]
        if t: s3["Tài"]=d["Tài"]/t; s3["Xỉu"]=d["Xỉu"]/t
    return s1,s2,s3


# ── N-Gram tối đa 8 phiên ────────────────────────────────
def _train_ngram():
    _ng.clear()
    h=history
    for ln in range(1,9):
        for i in range(len(h)-ln):
            pat="|".join(h[i:i+ln])
            _ng[pat][h[i+ln]] += 1

def _sc_ngram():
    sc={"Tài":0.0,"Xỉu":0.0}
    h=history
    for ln in range(min(8,len(h)),0,-1):
        pat="|".join(h[-ln:])
        d=_ng.get(pat)
        if not d: continue
        t=d["Tài"]+d["Xỉu"]
        if not t: continue
        w=ln*ln
        sc["Tài"]+=w*d["Tài"]/t
        sc["Xỉu"]+=w*d["Xỉu"]/t
    return sc


# ── Streak Reversal ──────────────────────────────────────
def _train_streak():
    for d in _sd.values(): d.clear()
    if not history: return
    cur,cnt=history[0],1
    for r in history[1:]:
        if r==cur: cnt+=1
        else: _sd[cur][cnt]+=1; cur,cnt=r,1
    _sd[cur][cnt]+=1

def _cur_streak():
    if not history: return None,0
    cur=history[-1]; cnt=1
    for r in reversed(history[:-1]):
        if r==cur: cnt+=1
        else: break
    return cur,cnt

def _sc_streak():
    cur,ln=_cur_streak()
    if not cur: return {"Tài":0.5,"Xỉu":0.5}
    dist=_sd[cur]
    ended =sum(v for k,v in dist.items() if k<=ln)
    longer=sum(v for k,v in dist.items() if k>ln)
    total =ended+longer
    if not total: return {"Tài":0.5,"Xỉu":0.5}
    other="Xỉu" if cur=="Tài" else "Tài"
    return {cur:longer/total, other:ended/total}


# ── Point Bias ───────────────────────────────────────────
def _sc_point(w=20):
    if len(history_pt)<5: return {"Tài":0.5,"Xỉu":0.5}
    avg=sum(history_pt[-w:])/len(history_pt[-w:])
    p_t=max(0.0,min(1.0,(avg-3)/15))
    return {"Tài":p_t,"Xỉu":1-p_t}


# ── Entropy ──────────────────────────────────────────────
def _entropy(w=30):
    r=history[-w:]; n=len(r)
    if n==0: return 1.0
    ct=r.count("Tài"); cx=n-ct
    if ct==0 or cx==0: return 0.0
    pt,px=ct/n,cx/n
    return -(pt*math.log2(pt)+px*math.log2(px))


# ── Adaptive weight ──────────────────────────────────────
def _aw(key, base):
    a=_acc[key]
    if a["n"]<15: return base
    return max(0.02, base*(1+2.5*(a["ok"]/a["n"]-0.5)))

def _win(sc):
    return "Tài" if sc.get("Tài",0)>=sc.get("Xỉu",0) else "Xỉu"

def _update_acc(actual):
    for k,p in _prev.items():
        if p:
            _acc[k]["n"]+=1
            if p==actual: _acc[k]["ok"]+=1

def _acc_pct(key):
    a=_acc[key]
    if a["n"]==0: return "Chưa có"
    return f"{a['ok']}/{a['n']} ({a['ok']/a['n']*100:.0f}%)"


# =================================================
# Lấy dữ liệu thật
# =================================================
def get_taixiu_data():
    url = "https://luck8bot.com/api/GetNewLottery/TaixiuMd5?id="
    try:
        res  = requests.get(url, timeout=5)
        data = res.json()
        if "data" not in data: return None
        info     = data["data"]
        phien    = int(info.get("Expect", 0))
        opencode = info.get("OpenCode", "0,0,0")
        dice     = [int(x) for x in opencode.split(",")]
        tong     = sum(dice)
        return phien, dice, tong
    except:
        return None


# =================================================
# Dự đoán – 5 mô hình Ensemble
# =================================================
def predict():
    if len(history) < 10:
        return "Đang chờ", 0

    _train_markov()
    _train_ngram()
    _train_streak()

    e        = _entropy()
    s1,s2,s3 = _sc_markov()
    sng      = _sc_ngram()
    ssk      = _sc_streak()
    spt      = _sc_point()

    w1  = _aw("m1", 0.10)
    w2  = _aw("m2", 0.15)
    w3  = _aw("m3", 0.20)
    wng = _aw("ng", 0.30*(1-e*0.3))
    wsk = _aw("sk", 0.15)
    wpt = _aw("pt", 0.10)
    tw  = w1+w2+w3+wng+wsk+wpt

    raw={}
    for r in ("Tài","Xỉu"):
        raw[r]=(
            w1*s1.get(r,0)+w2*s2.get(r,0)+w3*s3.get(r,0)
            +wng*sng.get(r,0)+wsk*ssk.get(r,0)+wpt*spt.get(r,0)
        )/tw

    s=raw["Tài"]+raw["Xỉu"]
    if s>0: raw={r:v/s for r,v in raw.items()}
    else:   raw={"Tài":0.5,"Xỉu":0.5}

    pred = "Tài" if raw["Tài"]>=raw["Xỉu"] else "Xỉu"
    conf = abs(raw["Tài"]-raw["Xỉu"])

    # Độ tin cậy thực – dựa trên accuracy lịch sử + biên độ
    counted=[_acc[k]["ok"]/_acc[k]["n"] for k in _acc if _acc[k]["n"]>=10]
    avg_acc=sum(counted)/len(counted) if counted else 0.5
    score  =(avg_acc-0.5)*2*0.6 + conf*0.4
    if score>=0.35:   tin_cay=85
    elif score>=0.20: tin_cay=70
    elif score>=0.10: tin_cay=60
    else:             tin_cay=50

    global _prev
    _prev={
        "m1":_win(s1),"m2":_win(s2),"m3":_win(s3),
        "ng":_win(sng),"sk":_win(ssk),"pt":_win(spt),
    }

    return pred, tin_cay


# =================================================
# Luồng chạy nền
# =================================================
def background_updater():
    global last_result

    last_phien = None

    while True:
        result = get_taixiu_data()

        if result:
            phien, dice, tong = result

            if phien != last_phien:
                ket_qua = "Tài" if tong >= 11 else "Xỉu"

                # Cập nhật accuracy TRƯỚC khi thêm phiên mới
                if len(history) >= 10:
                    _update_acc(ket_qua)

                # Lưu lịch sử – không giới hạn
                history.append(ket_qua)
                history_pt.append(tong)

                du_doan, tin_cay = predict()

                next_session = phien + 1

                # ── JSON GIỮ NGUYÊN FORMAT GỐC ──────────
                last_result = {
                    "Phiên":          phien,
                    "Xúc xắc 1":      dice[0],
                    "Xúc xắc 2":      dice[1],
                    "Xúc xắc 3":      dice[2],
                    "Tổng":           tong,
                    "Kết":            ket_qua,
                    "Phiên hiện tại": next_session,
                    "Dự đoán":        du_doan,
                    "Độ tin cậy":     tin_cay,
                    "ID":             "tuananh"
                }

                # ── IN TERMINAL ──────────────────────────
                so_phien        = len(history)
                cur_val,cur_len = _cur_streak()

                print("\n" + "="*40)
                print(f"  Phiên         : {phien}")
                print(f"  Xúc xắc      : {dice[0]}  {dice[1]}  {dice[2]}")
                print(f"  Tổng          : {tong}")
                print(f"  Kết quả       : {ket_qua}")
                print(f"  Chuỗi         : {cur_val} x{cur_len}" if cur_val else "  Chuỗi         : --")
                print(f"  Số phiên      : {so_phien}")
                print("-"*40)

                if du_doan == "Đang chờ":
                    print(f"  Dự đoán       : Chờ thêm {10-so_phien} phiên...")
                else:
                    print(f"  Dự đoán       : >>> {du_doan} <<<")
                    print(f"  Độ tin cậy    : {tin_cay}%")
                    print("-"*40)
                    print("  Accuracy mô hình:")
                    for lbl,key in [
                        ("Markov 1","m1"),("Markov 2","m2"),("Markov 3","m3"),
                        ("N-Gram  ","ng"),("Streak  ","sk"),("Point   ","pt"),
                    ]:
                        print(f"    {lbl} : {_acc_pct(key)}")

                print(f"  ID            : tuananh")
                print("="*40)

                last_phien = phien

        time.sleep(4)


# =================================================
# API
# =================================================
@app.route("/api/taixiumd5", methods=["GET"])
def taixiu():
    if last_result:
        return jsonify({"data": last_result})
    return jsonify({"status": "Đang lấy dữ liệu..."})


# =================================================
# RUN
# =================================================
if __name__ == "__main__":
    threading.Thread(target=background_updater, daemon=True).start()
    print("API Tài Xỉu đang chạy...")
    app.run(host="0.0.0.0", port=5000)
