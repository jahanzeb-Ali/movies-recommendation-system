from huggingface_hub import hf_hub_download
import pickle

@st.cache_resource
def load_matrix():
    path = hf_hub_download(repo_id="your-username/your-repo", filename="similarity.pkl")
    return pickle.load(open(path, "rb"))