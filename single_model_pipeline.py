import json 
import numpy as np
import pandas as pd 
import pdfplumber
from docx import Document 
from sentence_transformers import SentenceTransformer


def read_file(file_path):
    if file_path.endswith(".txt"):
        with open(file_path,"r",encoding="utf-8") as f:
            return f.read()
    
    elif file_path.endswith(".csv"):
        df=pd.read_csv(file_path)
        return df.to_string(index=False)
    
    elif file_path.endswith(".xlsx"):
    # Read all sheets
        xls = pd.ExcelFile(file_path, engine="openpyxl")
        chunks = []
        for sheet_name in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet_name)
            for _, row in df.iterrows():
                # Convert row into structured text
                row_text = " | ".join([f"{col}: {row[col]}" for col in df.columns])
                chunks.append(row_text)
        return "\n".join(chunks)

    
    elif file_path.endswith(".pdf"):
        text = ""
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""
        return text
    
    elif file_path.endswith(".docx"):
        doc=Document(file_path)
        return "\n".join([para.text for para in doc.paragraphs])
    
    else:
        raise ValueError("Unsupported file format")
    
def chunk_text(text,chunk_size=300,overlap=50):
    chunks = []
    start = 0

    while start <len(text):
        end=start+chunk_size
        chunks.append(text[start:end])
        start=end-overlap

    return chunks

def store_chunks_only(chunks):
    print(" Creating chunks file...")  # DEBUG

    with open("chunks_only.txt", "w", encoding="utf-8") as f:
        for i, chunk in enumerate(chunks):
            f.write(f"Chunk {i}:\n{chunk}\n")
            f.write("="*50 + "\n")

    print(" chunks_only.txt created!")


def generate_embeddings(model_name,chunks):
    model=SentenceTransformer(model_name)
    embeddings =model.encode(chunks)

    return embeddings,model

def store_data(chunks,embeddings,file_name):
    data=[]  

    for i in range(len(chunks)):
        data.append({
            "chunk":chunks[i],
            "embedding":embeddings[i].tolist()

        })  
    
    with open(file_name,"w",encoding="utf-8") as f:
        json.dump(data,f)

    print(f"Data stored in{file_name}")

def load_data(file_name):
    with open(file_name,"r",encoding="utf-8") as f:
        return json.load(f)

def cosine_similarity(a,b):
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0
    return np.dot(a,b) / (np.linalg.norm(a)* np.linalg.norm(b))

def retrieve(query,model,stored_data,top_k=3):
    query_embedding=model.encode([query])[0]

    results=[]

    for item in stored_data:
        chunk_embedding=np.array(item["embedding"])
        score=cosine_similarity(query_embedding,chunk_embedding)

        results.append((score,item["chunk"]))

    results.sort(reverse=True,key=lambda x:x[0])

    return results[:top_k]    


if __name__ == "__main__":

    file_path = input("Enter file path: ")

    #  Change model here (ONE at a time)
    model_name = "all-mpnet-base-v2"

    # Step 1: Read
    text = read_file(file_path)

    # Step 2: Chunk
    chunks = chunk_text(text)
    print(f" Total chunks: {len(chunks)}")
    store_chunks_only(chunks)

    # Step 3: Embedding
    embeddings, model = generate_embeddings(model_name, chunks)

    # Step 4: Store
    json_file = f"{model_name}_data.json"
    store_data(chunks, embeddings, json_file)

    # Step 5: Load
    stored_data = load_data(json_file)

    # Step 6: Query
    query = input("\nEnter your query: ")

    # Step 7: Retrieve
    results = retrieve(query, model, stored_data)

    print("\n🔍 Results:\n")
    for score, chunk in results:
        print(f"Score: {score:.4f}")
        print(chunk[:200])
        print("-"*50)

    