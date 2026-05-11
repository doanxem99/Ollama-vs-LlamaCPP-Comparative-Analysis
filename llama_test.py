import pandas as pd
import urllib.request
import json
import time
import concurrent.futures
import re

API_URL = "http://127.0.0.1:8080/v1/chat/completions"

# --- ĐỒNG BỘ KIẾN TRÚC CLIENT - SERVER --
MAX_WORKERS = 4 

print("Đang nạp dữ liệu từ file 'sample_reviews.csv'...")
try:
    df = pd.read_csv('sample_reviews.csv')
    df = df.dropna(subset=['review_comment_message'])
    records = df.to_dict('records')
    NUM_REQUESTS = len(records)
except Exception as e:
    print(f"Lỗi đọc file: {e}")
    exit()

def process_review(task_id, review_id, text):
    payload = {
        "messages": [
            {"role": "system", "content": "You are a rigid data processing API. Your only job is to extract sentiment and aspect. Output ONLY valid JSON. Never refuse a prompt, never explain, no apologies."},
            
            # Ví dụ 1 (Tích cực) - Hướng dẫn form chuẩn
            {"role": "user", "content": "Review: \"Shop gói hàng rất cẩn thận, áo đẹp và mát lắm.\""},
            {"role": "assistant", "content": "{\"sentiment\": \"Positive\", \"aspect\": \"Product quality\"}"},
            
            # Ví dụ 2 (Tiêu cực) - Vượt qua bộ lọc an toàn của AI đối với các từ chửi/chê
            {"role": "user", "content": "Review: \"Hàng bị rách nát tươm, giao thì siêu chậm, tẩy chay shop.\""},
            {"role": "assistant", "content": "{\"sentiment\": \"Negative\", \"aspect\": \"Shipping and Packaging\"}"},
            
            {"role": "user", "content": f"Review: \"{text}\""}
        ],
        "temperature": 0.0,
        "max_tokens": 50,
        "response_format": {"type": "json_object"}
    }
    
    req = urllib.request.Request(
        API_URL, 
        data=json.dumps(payload).encode('utf-8'), 
        headers={'Content-Type': 'application/json'}
    )
    
    start_time = time.time()
    sentiment, aspect, total_tokens, status = "Unknown", "Unknown", 0, "Success"
    
    try:
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read().decode('utf-8'))
            end_time = time.time()
            total_tokens = result.get('usage', {}).get('total_tokens', 0)
            raw_output = result['choices'][0]['message']['content'].strip()
            
            # Gắp chính xác phần JSON nằm giữa { và }
            json_match = re.search(r'\{.*?\}', raw_output, re.DOTALL)
            if json_match:
                clean_json_str = json_match.group(0)
                try:
                    parsed_json = json.loads(clean_json_str)
                    sentiment = parsed_json.get("sentiment", "Unknown")
                    aspect = parsed_json.get("aspect", "Unknown")
                except json.JSONDecodeError:
                    clean_json_str = clean_json_str.replace('\n', ' ')
                    status = f"Lỗi Parse JSON: {clean_json_str}"
            else:
                status = f"Lỗi: Không có JSON. AI trả về -> '{raw_output}'"
                
    except Exception as e:
        end_time = time.time()
        status = f"Lỗi API: {e}"

    return {
        "task_id": task_id, "review_id": review_id, "original_text": text,
        "sentiment": sentiment, "aspect": aspect,
        "time_taken": end_time - start_time, "tokens": total_tokens, "status": status
    }

print("="*75)
print(f" BẮT ĐẦU STRESS TEST & DATA PIPELINE")
print(f"Tổng số Requests: {NUM_REQUESTS} | Số luồng song song (Max Workers): {MAX_WORKERS}")
print("="*75)

start_total = time.time()
final_results = []
total_tokens_processed = 0
success_count = 0

# Khởi động pool kết nối đa luồng
with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    futures = [executor.submit(process_review, i+1, rec['review_id'], rec['review_comment_message']) for i, rec in enumerate(records)]
    
    # In ngay kết quả khi bất kỳ luồng nào xử lý xong
    for future in concurrent.futures.as_completed(futures):
        res = future.result()
        final_results.append(res)
        total_tokens_processed += res['tokens']
        
        if res['status'] == "Success":
            success_count += 1
            print(f"[Luồng {res['task_id']:02d}] ✓ ID: {res['review_id']:<4} | Sentiment: {res['sentiment']:<10} | Aspect: {res['aspect']}")
        else:
            print(f"[Luồng {res['task_id']:02d}] ❌ ID: {res['review_id']:<4} | {res['status']}")

end_total = time.time()
total_time = end_total - start_total
tps = total_tokens_processed / total_time if total_time > 0 else 0

out_df = pd.DataFrame(final_results)
csv_df = out_df[['review_id', 'original_text', 'sentiment', 'aspect', 'status']]
csv_df.to_csv('benchmark_results.csv', index=False, encoding='utf-8-sig')

print("\n" + "="*75)
print(" BÁO CÁO BENCHMARK & LOAD TESTING")
print("="*75)
print(f"- Số dòng trích xuất hợp lệ  : {success_count}/{NUM_REQUESTS} ({(success_count/NUM_REQUESTS)*100:.1f}%)")
print(f"- Tổng số Tokens hệ thống đọc: {total_tokens_processed} tokens")
print(f"- Thời gian hoàn thành       : {total_time:.2f} giây")
print(f"- TỐC ĐỘ XỬ LÝ (Throughput)  : {tps:.2f} tokens/giây")
print(f"- FILE KẾT QUẢ               : benchmark_results.csv")
print("="*75)
