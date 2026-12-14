"""One-hot encoding çalışması.

Çalıştırma:
    cd C:\\AI_calisma
    venv\\Scripts\\activate
    python onehot_calisma.py

İlk üç bölüm hiçbir kütüphane istemez. NumPy / pandas / scikit-learn / PyTorch
bölümleri yalnızca ilgili kütüphane kuruluysa çalışır, değilse atlanır.
"""

import importlib


def baslik(metin):
    print()
    print("=" * 60)
    print(metin)
    print("=" * 60)


def yukle(modul_adi, pip_adi=None):
    """Kütüphane kuruluysa modülü, değilse None döndürür."""
    try:
        return importlib.import_module(modul_adi)
    except ImportError:
        print(f"[atlandı] {modul_adi} kurulu değil -> pip install {pip_adi or modul_adi}")
        return None


# Örnek veri: kategorik (sayısal olmayan) bir sütun
renkler = ["kırmızı", "yeşil", "mavi", "yeşil", "kırmızı"]


# ---------------------------------------------------------------------------
# 1) Elle one-hot: kategori -> indeks -> vektör
# ---------------------------------------------------------------------------
baslik("1) Elle one-hot (saf Python)")

# Benzersiz kategorileri sıralayıp her birine bir indeks veriyoruz.
kategoriler = sorted(set(renkler))
indeks = {kategori: i for i, kategori in enumerate(kategoriler)}
print("Kategoriler :", kategoriler)
print("İndeks tablo:", indeks)


def one_hot(kategori):
    """Tek bir kategori için: kendi indeksinde 1, geri kalan her yerde 0."""
    vektor = [0] * len(kategoriler)
    vektor[indeks[kategori]] = 1
    return vektor


matris = [one_hot(renk) for renk in renkler]

print()
print(f"{'veri':<10} {'  '.join(kategoriler)}")
for renk, satir in zip(renkler, matris):
    print(f"{renk:<10} {satir}")


# ---------------------------------------------------------------------------
# 2) Geri çözme: vektör -> kategori
# ---------------------------------------------------------------------------
baslik("2) Geri çözme (1'in bulunduğu indeks = kategori)")

for satir in matris:
    print(satir, "->", kategoriler[satir.index(1)])


# ---------------------------------------------------------------------------
# 3) Neden one-hot? Etiket kodlamasıyla (0, 1, 2) fark
# ---------------------------------------------------------------------------
baslik("3) Neden düz sayı (0, 1, 2) yerine one-hot?")

print("Etiket kodlaması:", [indeks[renk] for renk in renkler])
print("  -> Model 'yeşil(2) > mavi(1) > kırmızı(0)' gibi var olmayan bir sıra sanabilir.")
print("One-hot'ta her kategori birbirine eşit uzaklıkta, sıra anlamı taşımaz.")
print(f"Bedeli: {len(kategoriler)} kategori = {len(kategoriler)} sütun (çok kategoride matris büyür).")


# ---------------------------------------------------------------------------
# 4) NumPy: birim matristen satır seçmek
# ---------------------------------------------------------------------------
baslik("4) NumPy")

np = yukle("numpy")
if np is not None:
    idx = np.array([indeks[renk] for renk in renkler])
    # np.eye(n) birim matristir; i. satırı, i. kategorinin one-hot vektörüdür.
    oh = np.eye(len(kategoriler), dtype=int)[idx]
    print("İndeksler:", idx)
    print(oh)
    print("Boyut:", oh.shape, "(örnek sayısı, kategori sayısı)")
    print("argmax ile geri çözme:", oh.argmax(axis=1))


# ---------------------------------------------------------------------------
# 5) pandas: get_dummies
# ---------------------------------------------------------------------------
baslik("5) pandas")

pd = yukle("pandas")
if pd is not None:
    df = pd.DataFrame({"renk": renkler, "fiyat": [10, 20, 15, 22, 9]})
    print(df)
    print()
    # Sadece kategorik sütun açılır, sayısal 'fiyat' sütunu olduğu gibi kalır.
    print(pd.get_dummies(df, columns=["renk"], dtype=int))


# ---------------------------------------------------------------------------
# 6) scikit-learn: OneHotEncoder (eğitimde görülmeyen kategoriyle birlikte)
# ---------------------------------------------------------------------------
baslik("6) scikit-learn")

if yukle("sklearn", "scikit-learn") is not None:
    from sklearn.preprocessing import OneHotEncoder

    # handle_unknown="ignore": eğitimde olmayan kategori hata vermez, satır tamamen 0 olur.
    enc = OneHotEncoder(handle_unknown="ignore")
    egitim = [[renk] for renk in renkler]  # sklearn 2 boyutlu girdi ister
    enc.fit(egitim)
    print("Öğrenilen kategoriler:", list(enc.categories_[0]))

    yeni = [["mavi"], ["sarı"]]  # 'sarı' eğitimde yoktu
    print("Yeni veri:", yeni)
    print(enc.transform(yeni).toarray().astype(int))


# ---------------------------------------------------------------------------
# 7) PyTorch: F.one_hot
# ---------------------------------------------------------------------------
baslik("7) PyTorch")

torch = yukle("torch")
if torch is not None:
    import torch.nn.functional as F

    etiketler = torch.tensor([indeks[renk] for renk in renkler])
    print(F.one_hot(etiketler, num_classes=len(kategoriler)))

print()
print("Bitti.")
