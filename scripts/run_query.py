import os
import sys

# Ensure project root is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nrsc_rag.utils.config import load_config
from nrsc_rag.engine.retriever import RagRetriever

def main():
    config = load_config()
    retriever = RagRetriever(config)
    
    print("\n===============================")
    print("NRSC RAG Search Engine")
    print("===============================\n")
    print("Type 'exit' or 'quit' to quit.")
    print("Type 'clear' or 'reset' to reset conversation history.\n")
    
    history = []
    
    while True:
        try:
            question = input("Q: ")
            if question.lower().strip() in ["exit", "quit", "q"]:
                break
                
            if question.lower().strip() in ["clear", "reset"]:
                history = []
                print("\nConversation history cleared!\n")
                continue
                
            print("\nSearching and generating answer...")
            answer = retriever.query(question, history=history)
            
            print(f"\nA: {answer}\n")
            
            history.append((question, answer))
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"\nError: {str(e)}\n")

if __name__ == "__main__":
    main()
