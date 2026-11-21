import os
import pandas as pd
import logging

# إعداد نظام الـ Logging (مطلب أساسي لجودة الكود)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_and_validate_data(file_path: str = "data/Resume.csv") -> pd.DataFrame:
    """
    مهمة الطالبة الثانية: 
    تحميل ملف السير الذاتية والتحقق من صحة امتداده، وجوده، وعدم كونه فارغاً.
    """
    try:
        # 1. التحقق من وجود الملف
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"ملف البيانات غير موجود في المسار المحدد: {file_path}")
        
        # 2. التحقق من أن الامتداد CSV
        if not file_path.endswith('.csv'):
            raise ValueError("صيغة الملف غير صحيحة. يجب أن يكون الملف بصيغة CSV.")
        
        # 3. قراءة البيانات باستخدام مكتبة Pandas
        df = pd.read_csv(file_path)
        
        # 4. التحقق من أن الملف يحتوي على بيانات وليست فارغة
        if df.empty:
            raise ValueError("ملف البيانات فارغ تماماً!")
            
        logging.info(f"تم تحميل الملف بنجاح! عدد السير الذاتية المتاحة: {len(df)}")
        return df

    except Exception as e:
        logging.error(f"حدث خطأ أثناء تحميل أو التحقق من البيانات: {e}")
        return None

# اختبار الكود إذا تم تشغيل هذا الملف مباشرة
if __name__ == "__main__":
    print("جاري اختبار تحميل البيانات...")
    df_test = load_and_validate_data()
    if df_test is not None:
        print("أول 3 أسطر من البيانات:")
        print(df_test.head(3))