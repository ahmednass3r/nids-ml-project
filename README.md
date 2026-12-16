# Network Intrusion Detection with Machine Learning

A university project that uses machine learning to tell normal network traffic from attacks. I trained five models on the CICIDS2017 dataset, compared them, and built a Streamlit dashboard to explore the results.

![Dashboard overview](screenshots/home.png)

## Results

XGBoost did best, with a weighted F1-score of 0.999 on 41,831 test flows. Random Forest (0.994) and Decision Tree (0.993) were close behind. SVM reached 0.912 and Logistic Regression 0.779.

I used 10% of the data. After cleaning, that left 209,154 flows, split 80/20 for training and testing. SVM was trained on 50,000 flows because it is slow on large datasets.

![XGBoost results for each traffic type](screenshots/evaluation.png)

The overall score hides one weak spot. XGBoost only found 77% of the botnet traffic, and the test set had just 43 examples of it.

## Dashboard

You can look through the data, train the models, and compare their results. You can also pick a single flow, see how a model labels it, and change its values to see if the answer changes.

![Checking a single flow](screenshots/prediction.png)

## Running it

You need Python 3.10 or newer.

```
git clone https://github.com/ahmednass3r/nids-ml-project.git
cd nids-ml-project
pip install -r requirements.txt
```

The dataset is too big for GitHub. I used [this copy from Kaggle](https://www.kaggle.com/datasets/sweety18/cicids2017-full-dataset), which has everything in one file, `combine.csv`. Download it and put the CSV in the `data` folder.

The original dataset comes from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html). Their separate CSV files should work too, but the results will be different.

To open the dashboard:

```
streamlit run app/streamlit_app.py
```

Then go to the Train page and click "Train models". On 10% of the data this takes several minutes, and the results are saved for next time.

You can also run everything from the terminal:

```
python main.py --sample 0.1
```

This saves the charts in `outputs`. Add `--binary` to only separate normal traffic from attacks.

## How it works

The code removes duplicate rows, fills in missing values, and drops columns that never change. It then scales the features, trains the models, and scores them on flows they have not seen. Most of the traffic is normal, so every model except XGBoost gives extra weight to the rarer attacks.

The main steps are in `main.py`, the code behind them is in `src`, and the dashboard is in `app`.

## Limitations

- It works on recorded traffic and does not monitor a live network.
- The Kaggle file has about 2.2 million flows and no brute force or web attack traffic, so those attacks were not tested.
- Training and test data come from the same dataset, so results on a real network could be worse.

## License

MIT
