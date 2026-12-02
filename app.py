import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.ticker import FuncFormatter


ROOT = Path(__file__).resolve().parent
NUMERIC_LABELS = {
    "year": "Год выпуска",
    "km_driven": "Пробег",
    "mileage": "Км на единицу топлива",
    "engine": "Объем двигателя",
    "max_power": "Мощность",
}
CATEGORY_LABELS = {
    "fuel": "Топливо",
    "seller_type": "Продавец",
    "transmission": "Коробка",
    "owner": "Владелец",
    "seats": "Мест",
}
EDA_LABELS = {
    "transmission": "Коробка передач",
    "fuel": "Топливо",
    "seller_type": "Продавец",
    "owner": "Владелец",
    "name": "Модель автомобиля",
}
VALUES = {
    "Diesel": "Дизель", "Petrol": "Бензин", "CNG": "Сжатый газ", "LPG": "Сжиженный газ",
    "Individual": "Частное лицо", "Dealer": "Дилер", "Trustmark Dealer": "Сертифицированный дилер",
    "Manual": "Механика", "Automatic": "Автомат",
    "First Owner": "Первый", "Second Owner": "Второй", "Third Owner": "Третий",
    "Fourth & Above Owner": "Четвертый или последующий", "Test Drive Car": "Тест-драйв",
}


def number(value):
    return f"{value:,.0f}".replace(",", " ")


def category_label(value):
    if isinstance(value, (int, float, np.number)):
        return str(int(value))
    return VALUES.get(value, value)


@st.cache_resource
def load_project():
    with (ROOT / "model.pickle").open("rb") as file:
        model = pickle.load(file)
    values = pd.read_csv(ROOT / "eda.csv", dtype=str, keep_default_na=False).set_index(["section", "key"])["value"]
    car = values["typical_car"].to_dict()
    for key in ("year", "km_driven", "engine", "seats"):
        car[key] = int(car[key])
    for key in ("mileage", "max_power"):
        car[key] = float(car[key])

    counts = values["price_counts"].rename(index=int).sort_index()
    edges = values["price_edges"].rename(index=int).sort_index()
    data = {
        "n_train": int(values.loc[("summary", "n_train")]),
        "typical_car": car,
        "price_counts": counts.astype(int).tolist(),
        "price_edges": edges.astype(float).tolist(),
        "transmission_median": values["transmission_median"].astype(float).to_dict(),
    }
    return model, data


def category_input(key):
    options = categories[key]
    value = defaults[key]
    return st.selectbox(CATEGORY_LABELS[key], options, index=options.index(value),
                        format_func=category_label)


def show_weights(values):
    ordered = values.sort_values()
    fig, ax = plt.subplots(figsize=(7, max(2.6, len(ordered) * 0.34)))
    ax.barh(ordered.index, ordered / 1000,
            color=["#376DA0" if value >= 0 else "#D61515" for value in ordered])
    ax.axvline(0, color="#6666666E", lw=0.8)
    ax.set_xlabel("Вклад в прогноз, тыс.")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


st.set_page_config(page_title="Оценка автомобиля", layout="centered")
st.title("Оценка подержанного автомобиля")

model, eda = load_project()
prep = model.named_steps["prep"]
defaults = eda["typical_car"]
text_columns = list(prep.named_transformers_["cat"].feature_names_in_)
cat_encoder = prep.named_transformers_["cat"]
seat_encoder = prep.named_transformers_["seats"].named_steps["onehot"]
categories = dict(zip(text_columns, [list(items) for items in cat_encoder.categories_]))
categories["seats"] = [int(x) for x in seat_encoder.categories_[0]]

predict_tab, eda_tab, weights_tab = st.tabs(["Прогноз", "Обучающие данные", "Веса модели"])
with predict_tab:
    st.write("Укажи характеристики машины, чтобы оценить ее цену.")
    with st.form("car"):
        left, right = st.columns(2)
        with left:
            year = st.number_input("Год выпуска", min_value=1900, max_value=2100,
                                   value=int(defaults["year"]))
            km = st.number_input("Пробег, км", min_value=0, value=int(defaults["km_driven"]), step=1000)
            engine = st.number_input("Объем двигателя, см³", min_value=1, value=int(defaults["engine"]), step=10)
            power = st.number_input("Мощность", min_value=0.0, value=float(defaults["max_power"]))
            mileage = st.number_input("Пробег на единицу топлива", min_value=0.0, value=float(defaults["mileage"]), help="Км/л для бензина")
        with right:
            fuel = category_input("fuel")
            seller = category_input("seller_type")
            transmission = category_input("transmission")
            owner = category_input("owner")
            seats = category_input("seats")
        submitted = st.form_submit_button("Рассчитать цену", type="primary")
    if submitted:
        car = pd.DataFrame([{
            "year": year, "km_driven": km, "engine": engine, "max_power": power,
            "mileage": mileage, "fuel": fuel, "seller_type": seller,
            "transmission": transmission, "owner": owner, "seats": seats,
        }])
        st.session_state["estimated_price"] = model.predict(car)[0]
    if "estimated_price" in st.session_state:
        price = st.session_state["estimated_price"]
        if price > 0:
            st.metric("Прогноз цены", f"{number(price)}")
        else:
            st.warning(f"Линейная модель дала {number(price)}. Для такой машины оценка ненадежна.")
    st.caption("В обучающей выборке представлены машины 1983–2020 годов выпуска.")

with eda_tab:
    st.subheader("Распределение цен")
    st.write(f"В трейне {number(eda['n_train'])} объявлений после удаления повторов.")
    edges = np.array(eda["price_edges"]) / 1000
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(edges[:-1], eda["price_counts"], width=np.diff(edges), align="edge",
           color="#281aa3", edgecolor="white", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks([30, 100, 300, 1000, 3000, 10000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: number(x)))
    ax.set(xlabel="Цена, тыс. ", ylabel="Число объявлений")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Как меняется цена по группам")
    column = st.selectbox("Сравнить машины по признаку", list(EDA_LABELS),
                          format_func=EDA_LABELS.get)
    st.image(str(ROOT / "plots" / f"{column}.png"))
    st.caption("Цена")
    if column == "transmission":
        median = eda["transmission_median"]
        st.write(f"Медианная цена с автоматом — {number(median['Automatic'])}, "
                 f"с механикой — {number(median['Manual'])}.")
    elif column == "name":
        st.write("Показаны 10 самых частых моделей.")
    elif column == "owner":
        st.write("В группе Test Drive Car всего четыре объявления.")


with weights_tab:
    coefs = pd.Series(model.named_steps["model"].coef_, index=prep.get_feature_names_out())
    st.subheader("Числовые признаки")
    st.write("Вес показывает, как меняется прогноз при росте признака на одно стандартное "
             "отклонение, если остальные признаки остаются прежними.")
    show_weights(coefs.loc[list(NUMERIC_LABELS)].rename(index=NUMERIC_LABELS))

    st.subheader("Категориальные признаки")
    key = st.selectbox("Показать веса для признака", list(CATEGORY_LABELS),
                       format_func=CATEGORY_LABELS.get)
    options = list(seat_encoder.categories_[0]) if key == "seats" else categories[key]
    drop_index = int(seat_encoder.drop_idx_[0] if key == "seats" else
                     cat_encoder.drop_idx_[text_columns.index(key)])
    st.write(f"Веса показывают разницу с базовой категорией «{category_label(options[drop_index])}» "
             "при тех же остальных признаках.")
    values = {category_label(option): (0.0 if i == drop_index else coefs.loc[f"{key}_{option}"])
              for i, option in enumerate(options)}
    show_weights(pd.Series(values))
