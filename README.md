# LinguaMind AI: WhatsApp-Integrated Bilingual Message Classifier

Language identification (English / Roman Urdu / Mixed) and intent classification
(greeting / question / request / complaint / thanks) with TF-IDF + Naive Bayes,
Logistic Regression and SVM, served through a web page and a WhatsApp number.

## Files
| File | Purpose |
|---|---|
| `LinguaMind_AI_ML_Project.ipynb` | Core ML work: dataset, preprocessing, TF-IDF, 3 classifiers, tuning, evaluation, plots, saves models |
| `data/linguamind_dataset.csv` | Starter dataset (5,250 rows from 600 hand-written seed messages) |
| `build_dataset.py`, `extra_seeds.py` | How the starter dataset was generated (explain this to your professor) |
| `text_utils.py` | Preprocessing + prediction helpers shared by notebook and app |
| `app.py` | Flask backend: web page, `/api/predict`, WhatsApp `/webhook` |
| `test_app.py` | Offline tests (`python test_app.py`) |
| `figures/` | Ready-made charts for your report / slides |
| `models/` | Trained models (re-created by the notebook) |

## 1. Train (Google Colab)
1. Upload `LinguaMind_AI_ML_Project.ipynb`, run all cells. When asked, upload `linguamind_dataset.csv`.
2. The last cell of section 8 downloads `models.zip`. Unzip it into a `models/` folder next to `app.py`.

## 2. Run the web interface locally
```bash
pip install -r requirements.txt     # same scikit-learn version as Colab (app warns if it differs)
python app.py                       # open http://localhost:5000
```

## 3. Connect WhatsApp (Meta WhatsApp Cloud API)
1. Create a Meta developer account and an app with the **WhatsApp** product. A test business number is created for you.
2. On **WhatsApp > API Setup** note the **Phone number ID**, generate an access token, and add your own phone as a recipient.
   (Dashboard tokens are temporary; regenerate when it expires or create a system-user token.)
3. Expose your local server: `ngrok http 5000` (or `cloudflared tunnel --url http://localhost:5000`).
4. Start the app with your secrets:
   ```bash
   export VERIFY_TOKEN=choose_any_secret
   export WHATSAPP_TOKEN=<access token>
   export PHONE_NUMBER_ID=<phone number id>
   export APP_SECRET=<app secret from App settings > Basic>   # enables signature check
   python app.py
   ```
5. In **WhatsApp > Configuration** set Callback URL `https://<your-tunnel>/webhook` and the same Verify token, then subscribe to the **messages** field.
6. Message the test number from your phone. You should receive the language and intent reply.

Notes: WhatsApp only moves text in and out. The prediction is made by your trained model. Meta's rules apply
(free-form replies are allowed inside the customer-service window that opens when the user messages you; the API version in `GRAPH_VERSION` should be checked against Meta's docs).
If you cannot get API access in time, demonstrate the web interface and show the webhook tests in `test_app.py`.

## 4. Improve the dataset (do this before submission)
Append real messages to the CSV: `text,language,intent,base_id,source` with `source=group_collected` and
`base_id` left empty. Remove names and phone numbers. Aim for 50+ messages per language per member. Re-run the notebook.
