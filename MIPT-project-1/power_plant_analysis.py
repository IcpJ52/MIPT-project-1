# =========================================================
#  Проект: анализ данных электростанции комбинированного цикла
#  (UCI Combined Cycle Power Plant)
#  <ФИО>, группа <...>, ЛФИ МФТИ
#
#  Зависимости: numpy, pandas, scikit-learn, matplotlib
#  (seaborn не используется)
# =========================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import (LinearRegression, Ridge, Lasso,
                                  RidgeCV, LassoCV)
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, mean_squared_error

# Оформление графиков — стандартными средствами matplotlib
plt.style.use("ggplot")
plt.rcParams["figure.dpi"] = 110
RNG = 42

# ---------------------------------------------------------
# 0. Данные
# ---------------------------------------------------------
# on_bad_lines="skip" — на случай обрезанной последней строки в файле
df = pd.read_csv("Power Plant Data.csv", on_bad_lines="skip")

# Проверка целостности файла (должно быть (9568, 5) и нули в isna)
print("Форма датасета:", df.shape)
print("Пропуски:\n", df.isna().sum())

FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"

X = df[FEATURES].to_numpy(dtype=float)
y = df[TARGET].to_numpy(dtype=float)

print("\nОписательные статистики:")
print(df[FEATURES + [TARGET]].describe().round(2))

# ---------------------------------------------------------
# 1. Train / test 75/25
# ---------------------------------------------------------
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, random_state=RNG
)
print(f"\ntrain: {X_tr.shape[0]}, test: {X_te.shape[0]}")

# Стандартизация: scaler обучаем ТОЛЬКО на train
scaler = StandardScaler().fit(X_tr)
X_tr_s = scaler.transform(X_tr)
X_te_s = scaler.transform(X_te)

# ---------------------------------------------------------
# 2. Тепловая карта корреляций (matplotlib)
# ---------------------------------------------------------
cols = FEATURES + [TARGET]
corr = df[cols].corr(method="pearson")

fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)

# Подписи осей
ax.set_xticks(range(len(cols)))
ax.set_yticks(range(len(cols)))
ax.set_xticklabels(cols, rotation=45, ha="right")
ax.set_yticklabels(cols)

# Числа в клетках
for i in range(len(cols)):
    for j in range(len(cols)):
        val = corr.iloc[i, j]
        # цвет текста: на тёмном фоне — белый, на светлом — чёрный
        color = "white" if abs(val) > 0.6 else "black"
        ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                color=color, fontsize=10)

ax.set_title("Парные корреляции Пирсона")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig("fig1_corr_heatmap.png")
plt.show()

# ---------------------------------------------------------
# 3. Мультиколлинеарность: собственные числа и κ
# ---------------------------------------------------------
# Для стандартизованных признаков матрица X^T X / n совпадает
# с корреляционной матрицей R.
R = np.corrcoef(X_tr, rowvar=False)
eigvals = np.sort(np.linalg.eigvalsh(R))  # по возрастанию
kappa = eigvals[-1] / eigvals[0]

print("\nСобственные числа R = X^T X / n:")
print(np.round(eigvals, 4))
print(f"Число обусловленности κ = λmax/λmin = {kappa:.2f}")


# VIF — дополнение: какой признак «раздувает» дисперсию
def vif_table(Xs, names):
    rows = []
    for j, name in enumerate(names):
        yj = Xs[:, j]
        Xj = np.delete(Xs, j, axis=1)
        r2j = LinearRegression().fit(Xj, yj).score(Xj, yj)
        rows.append((name, 1.0 / (1.0 - r2j)))
    return pd.DataFrame(rows, columns=["признак", "VIF"])


print("\nVIF:")
print(vif_table(X_tr_s, FEATURES).round(2).to_string(index=False))


# ---------------------------------------------------------
# 4. OLS и Ridge
# ---------------------------------------------------------
def metrics(model, Xs, ys):
    pred = model.predict(Xs)
    return r2_score(ys, pred), np.sqrt(mean_squared_error(ys, pred))


ols = LinearRegression().fit(X_tr_s, y_tr)

kf = KFold(n_splits=5, shuffle=True, random_state=RNG)
alphas_ridge = np.logspace(-2, 3, 100)
ridge = RidgeCV(alphas=alphas_ridge, cv=kf).fit(X_tr_s, y_tr)
print("\nRidge: оптимальная alpha =", ridge.alpha_)

print("\nСтандартизованные веса:")
print(pd.DataFrame({"признак": FEATURES,
                    "OLS": ols.coef_,
                    "Ridge": ridge.coef_}).round(3).to_string(index=False))

print("\nМетрики на тесте:")
for name, model in [("OLS", ols), ("Ridge", ridge)]:
    r2, rmse = metrics(model, X_te_s, y_te)
    print(f"{name:6s}: R2 = {r2:.4f}, RMSE = {rmse:.3f} МВт")

# Путь Ridge: как меняются веса при росте alpha
ridge_path = np.array([Ridge(alpha=a).fit(X_tr_s, y_tr).coef_
                       for a in alphas_ridge])

fig, ax = plt.subplots(figsize=(7, 4.5))
for j, name in enumerate(FEATURES):
    ax.plot(np.log10(alphas_ridge), ridge_path[:, j], label=name)
ax.axvline(np.log10(ridge.alpha_), ls="--", c="k", lw=1,
           label=f"alpha* = {ridge.alpha_:.3g}")
ax.set_xlabel(r"$\log_{10}\alpha$")
ax.set_ylabel("вес $w_j$")
ax.set_title("Путь Ridge-регуляризации")
ax.legend()
plt.tight_layout()
plt.savefig("fig2_ridge_path.png")
plt.show()

# ---------------------------------------------------------
# 5. Lasso
# ---------------------------------------------------------
alphas_lasso = np.logspace(-4, 0, 100)
lasso = LassoCV(alphas=alphas_lasso, cv=kf, max_iter=100_000,
                random_state=RNG).fit(X_tr_s, y_tr)
print("\nLasso: оптимальная alpha =", lasso.alpha_)
print(pd.DataFrame({"признак": FEATURES, "вес": lasso.coef_})
      .round(3).to_string(index=False))

# Путь регуляризации
lasso_path = np.array([Lasso(alpha=a, max_iter=100_000)
                      .fit(X_tr_s, y_tr).coef_ for a in alphas_lasso])

fig, ax = plt.subplots(figsize=(7, 4.5))
for j, name in enumerate(FEATURES):
    ax.plot(np.log10(alphas_lasso), lasso_path[:, j], label=name)
ax.axvline(np.log10(lasso.alpha_), ls="--", c="k", lw=1,
           label=f"alpha* = {lasso.alpha_:.3g}")
ax.set_xlabel(r"$\log_{10}\alpha$")
ax.set_ylabel("вес $w_j$")
ax.set_title("Путь Lasso-регуляризации (отбор признаков)")
ax.legend()
plt.tight_layout()
plt.savefig("fig3_lasso_path.png")
plt.show()

# При каком alpha признак «умирает»
print("\nОбнуление признаков (alpha, после которого вес = 0):")
for j, name in enumerate(FEATURES):
    nz = np.where(np.abs(lasso_path[:, j]) > 1e-12)[0]
    a_death = alphas_lasso[nz.max()] if len(nz) else np.nan
    print(f"  {name}: alpha > {a_death:.4g}")

# ---------------------------------------------------------
# 6. PCA и PCR
# ---------------------------------------------------------
pca = PCA().fit(X_tr_s)
expl = pca.explained_variance_ratio_
cum = np.cumsum(expl)
k95 = int(np.searchsorted(cum, 0.95) + 1)

print("\nДоли дисперсии:", np.round(expl, 4))
print("Накопленные:    ", np.round(cum, 4))
print(f"k для 95% дисперсии: {k95}")

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(range(1, len(cum) + 1), cum, "o-")
ax.axhline(0.95, ls="--", c="r")
ax.axvline(k95, ls=":", c="r")
ax.set_xlabel("число главных компонент")
ax.set_ylabel("накопленная доля дисперсии")
ax.set_title("PCA: накопленная объяснённая дисперсия")
plt.tight_layout()
plt.savefig("fig4_pca_variance.png")
plt.show()

Z_tr = pca.transform(X_tr_s)[:, :k95]
Z_te = pca.transform(X_te_s)[:, :k95]
pcr = LinearRegression().fit(Z_tr, y_tr)

# ---------------------------------------------------------
# 7. Итоговое сравнение
# ---------------------------------------------------------
rows = []
for name, model, Xte in [("OLS", ols, X_te_s),
                         ("Ridge", ridge, X_te_s),
                         ("Lasso", lasso, X_te_s),
                         ("PCR", pcr, Z_te)]:
    r2, rmse = metrics(model, Xte, y_te)
    rows.append((name, r2, rmse))

res = pd.DataFrame(rows, columns=["модель", "R2 (test)", "RMSE (test), МВт"])
print("\nИтоговое сравнение на тесте:")
print(res.round(4).to_string(index=False))
res.to_csv("model_comparison.csv", index=False)

# Веса PCR в исходном (стандартизованном) базисе — для интерпретации
w_pcr = pca.components_[:k95].T @ pcr.coef_
print("\nPCR-веса в исходном базисе:")
print(pd.DataFrame({"признак": FEATURES, "вес": w_pcr})
      .round(3).to_string(index=False))
# =========================================================
# 8. Автоматический вывод на основе посчитанных данных
# =========================================================
print("\n" + "=" * 62)
print(" АВТОМАТИЧЕСКИЙ ВЫВОД")
print("=" * 62)

# --- 8.1 Мультиколлинеарность ---
if kappa < 10:
    mc_level = "слабая"
elif kappa < 30:
    mc_level = "умеренная"
else:
    mc_level = "сильная"

vif_df = vif_table(X_tr_s, FEATURES).sort_values("VIF", ascending=False)
top1 = vif_df.iloc[0]
top2 = vif_df.iloc[1]

print(f"\n[1] Мультиколлинеарность")
print(f"    κ = {kappa:.2f} → {mc_level}.")
print(f"    Наибольшие VIF: {top1['признак']} = {top1['VIF']:.2f}, "
      f"{top2['признак']} = {top2['VIF']:.2f}.")
if mc_level in ("умеренная", "сильная"):
    print(f"    Проблема локальна: {top1['признак']} и {top2['признак']} "
          f"дублируют друг друга.")
    print(f"    Прогнозу это не мешает, но коэффициенты OLS при них нельзя "
          f"читать как независимые эффекты.")

# --- 8.2 Lasso: отбор признаков ---
kept = [FEATURES[j] for j in range(len(FEATURES))
        if abs(lasso.coef_[j]) > 1e-8]
dropped = [FEATURES[j] for j in range(len(FEATURES))
           if abs(lasso.coef_[j]) <= 1e-8]
print(f"\n[2] Lasso (alpha* = {lasso.alpha_:.4g})")
print(f"    Оставлены признаки: {', '.join(kept) if kept else 'все'}")
print(f"    Обнулены: {', '.join(dropped) if dropped else 'нет'}")

# --- 8.3 PCA ---
print(f"\n[3] PCA")
print(f"    k = {k95} компонент достаточно для 95% дисперсии.")
print(f"    Первая компонента объясняет {expl[0] * 100:.1f}% разброса.")

# --- 8.4 Регуляризация: OLS vs Ridge ---
diff_ols = abs(ols.coef_[0] - ols.coef_[1])  # |w_AT - w_V|
diff_ridge = abs(ridge.coef_[0] - ridge.coef_[1])
norm_ols = np.linalg.norm(ols.coef_)
norm_ridge = np.linalg.norm(ridge.coef_)
squeeze = 100 * (1 - norm_ridge / norm_ols)

print(f"\n[4] OLS vs Ridge (alpha* = {ridge.alpha_:.4g})")
print(f"    ||w||_2: OLS = {norm_ols:.3f}, Ridge = {norm_ridge:.3f} "
      f"(сжатие {squeeze:.1f}%)")
print(f"    |w_AT − w_V|: OLS = {diff_ols:.3f}, Ridge = {diff_ridge:.3f}")
if diff_ridge < diff_ols:
    print(f"    Ridge стянул разность весов AT и V — это и есть "
          f"борьба с мультиколлинеарностью.")

# --- 8.5 Сравнение моделей на тесте ---
best = res.loc[res["RMSE (test), МВт"].idxmin()]
spread = res["RMSE (test), МВт"].max() - best["RMSE (test), МВт"]

print(f"\n[5] Сравнение моделей на тесте")
for _, row in res.iterrows():
    mark = "  <-- лучшая" if row["модель"] == best["модель"] else ""
    print(f"    {row['модель']:6s}: R² = {row['R2 (test)']:.4f}, "
          f"RMSE = {row['RMSE (test), МВт']:.3f} МВт{mark}")
print(f"    Разброс RMSE между всеми моделями: {spread:.3f} МВт.")

# --- 8.6 Итоговая рекомендация ---
print(f"\n[6] Вывод")
if spread < 0.1 * best["RMSE (test), МВт"]:
    print(f"    По точности модели практически эквивалентны "
          f"(разница < 10% от RMSE).")
    print(f"    Критерий выбора — не точность, а цель задачи:")
    print(f"      • OLS   — максимальная простота, но веса при коррелирующих "
          f"признаках нестабильны;")
    print(f"      • Ridge — устойчивые веса, если важна стабильность "
          f"коэффициентов;")
    print(f"      • Lasso — интерпретируемый набор признаков: "
          f"{', '.join(kept)};")
    print(f"      • PCR   — проигрывает по интерпретируемости, "
          f"брать смысла мало.")
else:
    print(f"    {best['модель']} заметно точнее остальных "
          f"(разрыв {spread:.3f} МВт) — рекомендуется {best['модель']}.")
print("\n" + "=" * 62)
