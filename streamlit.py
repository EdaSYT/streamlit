%%writefile app.py
import streamlit as st
import pandas as pd
import plotly.express as px
from ortools.sat.python import cp_model

st.set_page_config(
    page_title="Montaj Hattı Dengeleme",
    layout="wide"
)

st.title("🏭 Montaj Hattı Dengeleme & Operatör Atama Sistemi")
st.write("Google OR-Tools CP-SAT Solver tabanlı gelişmiş optimizasyon arayüzü.")

st.sidebar.header("⚙️ Ayarlar")

with st.sidebar.expander("🏗️ Hat Parametreleri", expanded=True):
    L = st.number_input("Maksimum Yürüme Mesafesi (L)", 1, 20, 4)
    D = st.number_input("Hedef Üretim Miktarı (D)", 1, 100, 32)
    T = st.number_input("Vardiya Süresi (T - dk)", 60, 1000, 510)

with st.sidebar.expander("⚖️ Optimizasyon Kısıtları", expanded=True):
    U_MAX = st.slider("Maks. Operatör Doluluğu (U_MAX)", 0.10, 1.00, 0.95, 0.01)
    time_limit = st.slider("Çözüm Süresi Limiti (sn)", 5, 600, 60)

with st.sidebar.expander("📊 Senaryo Seçimi", expanded=True):
    scenario_type = st.radio(
        "Senaryo Türü",
        ["Tüm Senaryoları Hesapla", "Belirli Operatör Sayısı"]
    )

    selected_worker = None
    if scenario_type == "Belirli Operatör Sayısı":
        selected_worker = st.slider("Operatör Sayısı", 1, 36, 12)

I = range(1, 64)
J = range(1, 37)
W = range(1, 37)

t_raw = {
    1: 2.43,  2: 9.79,  3: 2.12,  4: 9.92,  5: 4.66,  6: 11.58,
    7: 1.01,  8: 1.44,  9: 9.66, 10: 10.30, 11: 0.49, 12: 7.13,
    13: 7.18, 14: 2.44, 15: 3.58, 16: 4.90, 17: 3.21, 18: 7.78,
    19: 11.27, 20: 11.35, 21: 0.80, 22: 3.31, 23: 9.83, 24: 0.80,
    25: 4.61, 26: 5.20, 27: 11.89, 28: 6.30, 29: 13.32, 30: 0.98,
    31: 14.20, 32: 6.13, 33: 0.98, 34: 14.49, 35: 3.14, 36: 12.12,
    37: 1.07, 38: 5.14, 39: 5.63, 40: 0.57, 41: 10.13, 42: 0.90,
    43: 1.39, 44: 1.43, 45: 0.51, 46: 10.74, 47: 5.65, 48: 7.38,
    49: 1.71, 50: 15.09, 51: 7.31, 52: 6.93, 53: 10.72, 54: 1.31,
    55: 6.45, 56: 2.39, 57: 0.89, 58: 11.06, 59: 8.02, 60: 6.48,
    61: 3.13, 62: 0.53, 63: 7.74
}

SCALE = 100
t = {i: int(round(t_raw[i] * SCALE)) for i in t_raw}

P = [(i, i + 1) for i in range(1, 63)]
d = {j: {k: 2 * abs(j - k) for k in J} for j in J}
BIG_M = sum(t.values())


def solve_model(exact_workers=None, time_limit=60):
    model = cp_model.CpModel()

    x = {(i, j): model.NewBoolVar(f"x_{i}_{j}") for i in I for j in J}
    y = {(w, j): model.NewBoolVar(f"y_{w}_{j}") for w in W for j in J}
    z = {w: model.NewBoolVar(f"z_{w}") for w in W}

    l = {j: model.NewIntVar(0, BIG_M, f"l_{j}") for j in J}
    q = {(w, j): model.NewIntVar(0, BIG_M, f"q_{w}_{j}") for w in W for j in J}

    C = model.NewIntVar(0, BIG_M, "C")

    for i in I:
        model.Add(sum(x[i, j] for j in J) == 1)

    for i, h in P:
        model.Add(
            sum(j * x[i, j] for j in J)
            <=
            sum(j * x[h, j] for j in J)
        )

    for j in J:
        model.Add(l[j] == sum(t[i] * x[i, j] for i in I))

    for j in J:
        model.Add(sum(y[w, j] for w in W) == 1)

    for w in W:
        for j in J:
            model.Add(y[w, j] <= z[w])

    for w in W:
        for j in J:
            model.Add(q[w, j] <= l[j])
            model.Add(q[w, j] <= BIG_M * y[w, j])
            model.Add(q[w, j] >= l[j] - BIG_M * (1 - y[w, j]))

    for w in W:
        model.Add(sum(q[w, j] for j in J) <= C)

    for j in J:
        model.Add(l[j] <= C)

    for w in W:
        for j in J:
            for k in J:
                if j < k and d[j][k] > L:
                    model.Add(y[w, j] + y[w, k] <= 1)

    for w in W:
        model.Add(
            D * sum(q[w, j] for j in J)
            <= int(U_MAX * T * SCALE)
        )

    if exact_workers is not None:
        model.Add(sum(z[w] for w in W) == exact_workers)

    model.Minimize(C)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 1

    status = solver.Solve(model)

    if status not in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
        return None

    C_value = solver.Value(C) / SCALE

    solution = {
        "status": solver.StatusName(status),
        "C": C_value,
        "used_workers": sum(solver.Value(z[w]) for w in W),
        "reachable_output": T / C_value if C_value > 0 else 0,
        "meets_target": T / C_value >= D if C_value > 0 else False,
        "ops_of_station": {},
        "station_loads": {},
        "stations_of_worker": {},
        "worker_load_product": {},
        "worker_load_shift": {},
        "worker_U": {}
    }

    for j in J:
        solution["ops_of_station"][j] = [
            i for i in I if solver.Value(x[i, j]) == 1
        ]
        solution["station_loads"][j] = solver.Value(l[j]) / SCALE

    for w in W:
        stations = [
            j for j in J if solver.Value(y[w, j]) == 1
        ]

        if stations:
            product_load = sum(solver.Value(q[w, j]) for j in J) / SCALE
            shift_load = D * product_load
            U = 100 * shift_load / T

            solution["stations_of_worker"][w] = stations
            solution["worker_load_product"][w] = product_load
            solution["worker_load_shift"][w] = shift_load
            solution["worker_U"][w] = U

    return solution


if st.button("🚀 Tüm Senaryoları Hesapla ve Analiz Et"):
    with st.spinner("Model çözülüyor..."):
        results = {}

        if scenario_type == "Belirli Operatör Sayısı":
            results[selected_worker] = solve_model(selected_worker, time_limit)
        else:
            progress = st.progress(0)

            for eps in range(1, 37):
                results[eps] = solve_model(eps, time_limit)
                progress.progress(eps / 36)

    rows = []

    for eps, res in results.items():
        if res is None:
            rows.append({
                "İşçi Sayısı": eps,
                "Çevrim Süresi": None,
                "Kapasite": None,
                "Durum": "Uygun Değil"
            })
        else:
            rows.append({
                "İşçi Sayısı": eps,
                "Çevrim Süresi": round(res["C"], 2),
                "Kapasite": round(res["reachable_output"], 2),
                "Durum": "Uygun" if res["meets_target"] else "Hedef Sağlanmadı"
            })

    df_summary = pd.DataFrame(rows)

    st.subheader("📌 Senaryo Sonuçları")
    st.dataframe(df_summary, use_container_width=True)

    feasible_df = df_summary.dropna()

    if not feasible_df.empty:
        col1, col2, col3 = st.columns(3)

        best_idx = feasible_df["Çevrim Süresi"].idxmin()
        best_row = feasible_df.loc[best_idx]

        col1.metric("En İyi Çevrim Süresi", f"{best_row['Çevrim Süresi']} dk")
        col2.metric("Operatör Sayısı", int(best_row["İşçi Sayısı"]))
        col3.metric("Kapasite", best_row["Kapasite"])

        fig = px.line(
            feasible_df,
            x="İşçi Sayısı",
            y="Çevrim Süresi",
            markers=True,
            title="Operatör Sayısına Göre Çevrim Süresi"
        )
        st.plotly_chart(fig, use_container_width=True)

        detail_worker = st.sidebar.slider(
            "Detaylı Rapor İçin Operatör Seç",
            int(feasible_df["İşçi Sayısı"].min()),
            int(feasible_df["İşçi Sayısı"].max()),
            int(best_row["İşçi Sayısı"])
        )

        if detail_worker in results and results[detail_worker] is not None:
            res = results[detail_worker]

            st.subheader(f"📋 Detaylı Rapor | {detail_worker} Operatör")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Çevrim Süresi", f"{res['C']:.2f} dk")
            c2.metric("Kullanılan Operatör", res["used_workers"])
            c3.metric("Ulaşılabilir Üretim", f"{res['reachable_output']:.2f}")
            c4.metric("Hedef", "✅ Sağlandı" if res["meets_target"] else "❌ Sağlanmadı")

            st.subheader("🏭 İstasyon Yükleri")

            station_df = pd.DataFrame({
                "İstasyon": list(res["station_loads"].keys()),
                "Operasyonlar": [
                    ", ".join(map(str, res["ops_of_station"][j]))
                    for j in res["station_loads"].keys()
                ],
                "Süre": list(res["station_loads"].values())
            })

            st.dataframe(station_df, use_container_width=True)

            fig_station = px.bar(
                station_df,
                x="İstasyon",
                y="Süre",
                title="İstasyon Bazlı Süre Dağılımı"
            )
            st.plotly_chart(fig_station, use_container_width=True)

            st.subheader("👷 Operatör Atamaları")

            worker_df = pd.DataFrame({
                "Operatör": list(res["stations_of_worker"].keys()),
                "Sorumlu İstasyonlar": [
                    ", ".join(map(str, v))
                    for v in res["stations_of_worker"].values()
                ],
                "Ürün Başı Yük": [
                    round(res["worker_load_product"][w], 2)
                    for w in res["stations_of_worker"].keys()
                ],
                "Vardiya Yükü": [
                    round(res["worker_load_shift"][w], 2)
                    for w in res["stations_of_worker"].keys()
                ],
                "Verimlilik (%)": [
                    round(res["worker_U"][w], 2)
                    for w in res["stations_of_worker"].keys()
                ]
            })

            st.dataframe(worker_df, use_container_width=True)

            fig_worker = px.bar(
                worker_df,
                x="Operatör",
                y="Verimlilik (%)",
                title="Operatör Doluluk Oranları"
            )
            st.plotly_chart(fig_worker, use_container_width=True)

            csv = df_summary.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "📥 Senaryo Sonuçlarını CSV İndir",
                csv,
                "senaryo_sonuclari.csv",
                "text/csv"
            )
    else:
        st.warning("Uygun çözüm bulunamadı.")
