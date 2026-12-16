# Adapted from Code Institute Churnometer walkthrough
from app_pages.multipage import MultiPage

# Load each page's script
from app_pages.page_summary import page_summary_body
from app_pages.page_sale_price_study import page_sale_price_study_body
from app_pages.page_predict_price import page_predict_price_body
from app_pages.page_hypothesis import page_hypothesis_body
from app_pages.page_ml_performance import page_ml_performance_body

# Create the app and add its pages, in menu order
app = MultiPage(app_name="Heritage Housing Issues")

app.add_page("Project Summary", page_summary_body)
app.add_page("Sale Price Study", page_sale_price_study_body)
app.add_page("Predict Sale Price", page_predict_price_body)
app.add_page("Project Hypothesis and Validation", page_hypothesis_body)
app.add_page("ML: Predict Sale Price", page_ml_performance_body)

app.run()
