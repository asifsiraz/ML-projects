British Airways Review Analysis — NLP Sentiment

British_Airways_Reviews.ipynb

Scraped 5,000+ customer reviews and built a sentiment classifier to figure out what actually makes passengers happy or angry.
Used TF-IDF + SVM, hit 0.90 accuracy. 
The more interesting part was the aspect-level analysis  breaking down sentiment separately for crew, food, delays, and baggage rather than just "positive/negative overall."
Built an interactive dashboard that cuts CX analysis time significantly.

Stack: Python, BeautifulSoup, scikit-learn, TF-IDF, SVM, Matplotlib
