import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, RidgeCV, LassoCV
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, mean_squared_error

plt.style.use("ggplot")
plt.rcParams["figure.dpi"] = 110
RNG = 42

df = pd.read_csv("Power Plant Data.csv")
FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"
X = df[FEATURES].to_numpy(dtype=float)
y = df[TARGET].to_numpy(dtype=float)
print("\nСтатистика:")
print(df[FEATURES + [TARGET]].describe().round(2))

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=RNG)
print(f"\ntrain: {X_tr.shape[0]}, test: {X_te.shape[0]}")

scaler = StandardScaler().fit(X_tr)
X_tr_s = scaler.transform(X_tr)
X_te_s = scaler.transform(X_te)

cols = FEATURES + [TARGET]
corr = df[cols].corr(method="pearson")
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(cols)))
ax.set_yticks(range(len(cols)))
ax.set_xticklabels(cols, rotation=45, ha="right")
ax.set_yticklabels(cols)
for i in range(len(cols)):
    for j in range(len(cols)):
        val = corr.iloc[i, j]
        color = "white" if abs(val) > 0.6 else "black"
        ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=color, fontsize=10)
ax.set_title("Парные корреляции Пирсона")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig("fig1.png")
# plt.show()

R = np.corrcoef(X_tr, rowvar=False)
eigvals = np.sort(np.linalg.eigvalsh(R))
kappa = eigvals[-1] / eigvals[0]
print(f"Число обусловленности κ = λmax/λmin = {kappa:.2f}")


def vif_table(Xs, names):
    rows = []
    for j, name in enumerate(names):
        yj = Xs[:, j]
        Xj = np.delete(Xs, j, axis=1)
        r2j = LinearRegression().fit(Xj, yj).score(Xj, yj)
        rows.append((name, 1 / (1 - r2j)))
    return pd.DataFrame(rows, columns=["признак", "VIF"])


print("\nVIF:")
print(vif_table(X_tr_s, FEATURES).round(2).to_string(index=False))


def metrics(model, Xs, ys):
    pred = model.predict(Xs)
    return r2_score(ys, pred), np.sqrt(mean_squared_error(ys, pred))


ols = LinearRegression().fit(X_tr_s, y_tr)
kf = KFold(n_splits=5, shuffle=True, random_state=RNG)
alphas_ridge = np.logspace(-2, 3, 100)
ridge = RidgeCV(alphas=alphas_ridge, cv=kf).fit(X_tr_s, y_tr)
print("\nRidge: оптимальная \u03b1 =", ridge.alpha_)

print("\nСтандартизованные веса:")
print(pd.DataFrame({"признак": FEATURES, "OLS": ols.coef_, "Ridge": ridge.coef_}).round(3).to_string(index=False))
print("\nТест:")
for name, model in [("OLS", ols), ("Ridge", ridge)]:
    r2, rmse = metrics(model, X_te_s, y_te)
    print(f"{name:6s}: R2 = {r2:.4f}, RMSE = {rmse:.3f} МВт")

ridge_path = np.array([Ridge(alpha=a).fit(X_tr_s, y_tr).coef_ for a in alphas_ridge])
fig, ax = plt.subplots(figsize=(8, 6))
for j, name in enumerate(FEATURES):
    ax.plot(np.log10(alphas_ridge), ridge_path[:, j], label=name)
ax.axvline(np.log10(ridge.alpha_), ls="--", c="k", lw=1, label=f"\u03b1 = {ridge.alpha_:.3g}")
ax.set_xlabel(r"$\log_{10}\alpha$")
ax.set_ylabel("вес $w_j$")
ax.set_title("Ridge")
ax.legend()
plt.tight_layout()
plt.savefig("fig2.png")
# plt.show()

alphas_lasso = np.logspace(-4, 0, 100)
lasso = LassoCV(alphas=alphas_lasso, cv=kf, max_iter=100_000, random_state=RNG).fit(X_tr_s, y_tr)
print("\nLasso: оптимальная \u03b1 =", lasso.alpha_)
print(pd.DataFrame({"признак": FEATURES, "вес": lasso.coef_}).round(3).to_string(index=False))
lasso_path = np.array([Lasso(alpha=a, max_iter=100_000).fit(X_tr_s, y_tr).coef_ for a in alphas_lasso])
fig, ax = plt.subplots(figsize=(8, 6))
for j, name in enumerate(FEATURES):
    ax.plot(np.log10(alphas_lasso), lasso_path[:, j], label=name)
ax.axvline(np.log10(lasso.alpha_), ls="--", c="k", lw=1, label=f"\u03b1 = {lasso.alpha_:.3g}")
ax.set_xlabel(r"$\log_{10}\alpha$")
ax.set_ylabel("вес $w_j$")
ax.set_title("Lasso")
ax.legend()
plt.tight_layout()
plt.savefig("fig3.png")
# plt.show()

pca = PCA().fit(X_tr_s)
expl = pca.explained_variance_ratio_
cm_sm = np.cumsum(expl)
k95 = int(np.searchsorted(cm_sm, 0.95) + 1)
print("\nДоли дисперсии:", np.round(expl, 4))
print("Накопленные:", np.round(cm_sm, 4))
print(f"k для 95% дисперсии: {k95}")
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(range(1, len(cm_sm) + 1), cm_sm, "o-")
ax.axhline(0.95, ls="--", c="r")
ax.axvline(k95, ls=":", c="r")
ax.set_xlabel("число главных компонент")
ax.set_ylabel("накопленная доля дисперсии")
ax.set_title("PCA")
plt.tight_layout()
plt.savefig("fig4.png")
# plt.show()

Z_tr = pca.transform(X_tr_s)[:, :k95]
Z_te = pca.transform(X_te_s)[:, :k95]
pcr = LinearRegression().fit(Z_tr, y_tr)
rows = []
for name, model, Xte in [("OLS", ols, X_te_s), ("Ridge", ridge, X_te_s), ("Lasso", lasso, X_te_s), ("PCR", pcr, Z_te)]:
    r2, rmse = metrics(model, Xte, y_te)
    rows.append((name, r2, rmse))
res = pd.DataFrame(rows, columns=["модель", "R2 (test)", "RMSE (test), МВт"])
print("\nИтоговое сравнение на тесте:")
print(res.round(4).to_string(index=False))
res.to_csv("model_comparison.csv", index=False)
w_pcr = pca.components_[:k95].T @ pcr.coef_
print("\nPCR-веса в исходном базисе:")
print(pd.DataFrame({"признак": FEATURES, "вес": w_pcr}).round(3).to_string(index=False))

if kappa < 10:
    mc_level = "слабая"
elif kappa < 30:
    mc_level = "умеренная"
else:
    mc_level = "сильная"
vif_df = vif_table(X_tr_s, FEATURES).sort_values("VIF", ascending=False)
top1 = vif_df.iloc[0]
top2 = vif_df.iloc[1]
print(f"\nМультиколлинеарность")
print(f"κ = {kappa:.2f} -> {mc_level}.")
print(f"Наибольшие VIF: {top1['признак']} = {top1['VIF']:.2f}, "f"{top2['признак']} = {top2['VIF']:.2f}.")
if mc_level in ("умеренная", "сильная"):
    print(f"Проблема локальна: {top1['признак']} и {top2['признак']} "f"дублируют друг друга.")
    print(f"Прогнозу это не мешает, но коэффициенты OLS при них нельзя "f"читать как независимые эффекты.")

kept = [FEATURES[j] for j in range(len(FEATURES)) if abs(lasso.coef_[j]) > 10 ** (-8)]
dropped = [FEATURES[j] for j in range(len(FEATURES)) if abs(lasso.coef_[j]) <= 1e-8]
print(f"\nLasso (\u03b1 = {lasso.alpha_:.4g})")
print(f"Оставлены признаки: {', '.join(kept) if kept else 'все'}")
print(f"Обнулены: {', '.join(dropped) if dropped else 'нет'}")

print(f"\nPCA")
print(f"k = {k95} компонент достаточно для 95% дисперсии.")
print(f"Первая компонента объясняет {expl[0] * 100:.1f}% разброса.")

print(f"\nСравнение моделей на тесте")
for _, row in res.iterrows():
    print(f"{row['модель']:6s}: R² = {row['R2 (test)']:.4f}, "f"RMSE = {row['RMSE (test), МВт']:.3f} МВт")
