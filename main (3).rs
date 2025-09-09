use anyhow::Result;
use lopdf::Document;
use ndarray::{Array1, ArrayView1};
use ollama_rs::{generation::completion::request::GenerationRequest, Ollama};
use rust_bert::pipelines::sentence_embeddings::{
    SentenceEmbeddingsBuilder, SentenceEmbeddingsModelType,
};
use std::path::Path;

// --- 1. استخلاص النص من PDF ---
fn extract_text_from_pdf<P: AsRef<Path>>(path: P) -> Result<String> {
    let doc = Document::load(path)?;
    let mut full_text = String::new();

    // استخلاص النص من كل الصفحات
    for page_id in doc.get_pages().keys() {
        let text = doc.extract_text(&[*page_id]).unwrap_or_default();
        full_text.push_str(&text);
        full_text.push('\n');
    }
    Ok(full_text)
}

// --- 2. تقسيم النص ---
fn split_text<'a>(text: &'a str, chunk_size: usize) -> Vec<&'a str> {
    text.as_bytes()
        .chunks(chunk_size)
        .map(std::str::from_utf8)
        .filter_map(Result::ok)
        .collect()
}

// --- 3. توليد التضمينات (Embeddings) ---
fn generate_embeddings(chunks: &[&str]) -> Result<Vec<Array1<f32>>> {
    println!("جارٍ تحميل نموذج التضمين...");
    let model = SentenceEmbeddingsBuilder::remote(SentenceEmbeddingsModelType::AllMiniLmL12V2)
        .create_model()?;
    println!("نموذج التضمين جاهز.");

    println!("جارٍ توليد التضمينات للأجزاء...");
    let embeddings = model.encode(chunks)?;
    println!("تم توليد {} تضمينًا.", embeddings.len());

    Ok(embeddings.into_iter().map(Array1::from).collect())
}

// --- 4. حساب تشابه الجيب التمامي والبحث ---
fn cosine_similarity(a: &ArrayView1<f32>, b: &ArrayView1<f32>) -> f32 {
    let dot_product = a.dot(b);
    let norm_a = a.dot(a).sqrt();
    let norm_b = b.dot(b).sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        dot_product / (norm_a * norm_b)
    }
}

fn search<'a>(
    query_embedding: &Array1<f32>,
    embeddings: &'a [Array1<f32>],
    chunks: &'a [&'a str],
    top_k: usize,
) -> Vec<&'a str> {
    let mut similarities: Vec<(f32, &'a str)> = embeddings
        .iter()
        .zip(chunks.iter())
        .map(|(embedding, &chunk)| {
            (
                cosine_similarity(&query_embedding.view(), &embedding.view()),
                chunk,
            )
        })
        .collect();

    similarities.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());

    similarities
        .into_iter()
        .take(top_k)
        .map(|(_, chunk)| chunk)
        .collect()
}

// --- 5. التفاعل مع Ollama ---
async fn ask_ollama(prompt: String) -> Result<String> {
    println!("جارٍ إرسال الطلب إلى Ollama...");
    let ollama = Ollama::default();
    let model = "llama3.1".to_string(); // تأكد من وجود هذا النموذج

    let res = ollama
        .generate(GenerationRequest::new(model, prompt))
        .await?;

    println!("تم استلام الرد من Ollama.");
    Ok(res.response)
}


// --- 6. الدالة الرئيسية ---
#[tokio::main]
async fn main() -> Result<()> {
    // قم بإنشاء ملف PDF وهمي للاختبار
    // في بيئة حقيقية، ستحتاج إلى رفع ملفك
    let pdf_content = "هذا هو محتوى تجريبي لكتاب يتحدث عن الذكاء الاصطناعي. الفصل الثاني يركز على الشبكات العصبية.";
    std::fs::write("my_book.pdf.txt", pdf_content)?; // نستخدم txt كمثال بسيط
    println!("تم إنشاء ملف PDF وهمي.");
    
    // 1. استخلاص النص من الكتاب (نقرأ من ملفنا الوهمي)
    let text = std::fs::read_to_string("my_book.pdf.txt")?;
    println!("تم استخلاص النص بنجاح.");
    
    // 2. تقسيم النص إلى أجزاء
    let chunks = split_text(&text, 256); // حجم أصغر مناسب للنص القصير
    println!("تم تقسيم النص إلى {} جزء.", chunks.len());
    
    // 3. توليد التضمينات
    let embeddings = generate_embeddings(&chunks)?;
    
    // 4. سؤال المستخدم
    let user_question = "ماذا يتناول الفصل الثاني؟";
    println!("\nسؤال المستخدم: {}", user_question);
    
    // 5. توليد تضمين للسؤال والبحث عن السياق
    println!("جارٍ البحث عن السياق ذي الصلة...");
    let query_embedding = generate_embeddings(&[user_question])?[0].clone();
    let context_chunks = search(&query_embedding, &embeddings, &chunks, 1); // نأخذ أفضل جزء
    let context = context_chunks.join("\n\n");
    println!("السياق المسترجع: \n---\n{}\n---", context);
    
    // 6. بناء الموجه (Prompt) وإرساله إلى أولاما
    let prompt = format!(
        "Based on the following context, answer the user's question.\n\nContext:\n{}\n\nQuestion: {}",
        context, user_question
    );
    
    let answer = ask_ollama(prompt).await?;
    println!("\nإجابة النموذج:\n{}", answer);
    
    Ok(())
}
