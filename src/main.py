import readline


def main():
    print("\n=== PDF RAG System ===")
    
    while True:
        print("\nOptions:")
        print("1. Create index")
        print("2. Delete index")
        print("3. Add PDF to existing index")
        print("4. Search in existing index")
        print("5. List indices")
        print("6. Exit")
        
        choice = input("\nEnter choice (1-6): ").strip()
        
        if choice == "1":
            from es_client import create_index
            index_name = input("Enter index name: ").strip()
            if index_name:
                create_index(index_name)
            input("\nPress Enter to go back to Options")
        
        elif choice == "2":
            from es_client import delete_index
            index_name = input("Enter index name: ").strip()
            if index_name:
                delete_index(index_name)
            input("\nPress Enter to go back to Options")
        
        elif choice == "3":
            from es_client import index_exists
            index_name = input("Enter index name: ").strip()
            if not index_name:
                print("Invalid index name")
                input("\nPress Enter to go back to Options")
            elif not index_exists(index_name):
                print(f'Index "{index_name}" does not exist')
                input("\nPress Enter to go back to Options")
            else:
                import os
                pdf_path = input("Enter PDF path: ").strip()
                if not pdf_path:
                    print("Invalid PDF path")
                    input("\nPress Enter to go back to Options")
                elif not os.path.exists(pdf_path):
                    print("PDF file not found")
                    input("\nPress Enter to go back to Options")
                else:
                    from document import process_pdf
                    process_pdf(index_name, pdf_path)
                    input("\nPress Enter to go back to Options")
        
        elif choice == "4":
            from es_client import index_exists, index_is_empty
            index_name = input("Enter index name: ").strip()
            if not index_name:
                print("Invalid index name")
                input("\nPress Enter to go back to Options")
            elif not index_exists(index_name):
                print(f'Index "{index_name}" does not exist')
                input("\nPress Enter to go back to Options")
            elif index_is_empty(index_name):
                print(f'Index "{index_name}" is empty')
                input("\nPress Enter to go back to Options")
            else:
                query = input("Enter search query: ").strip()
                if not query:
                    print("Invalid search query")
                    input("\nPress Enter to go back to Options")
                else:
                    import time
                    start_time = time.time()
                    from search import hybrid_search
                    answer = hybrid_search(query, index_name)
                    elapsed_time = int(time.time() - start_time)
                    if answer:
                        print(f"\nAnswer (took {elapsed_time} seconds to generate):\n{answer}\n")
                    else:
                        print("\nNo results found.\n")
                    input("\nPress Enter to go back to Options")
        
        elif choice == "5":
            from es_client import list_indices
            indices = list_indices()
            if indices:
                print("\nAvailable indices:")
                for idx in indices:
                    print(f"  - {idx['name']}: {idx['size']}")
            else:
                print("\nNo indices found")
            input("\nPress Enter to go back to Options")
        
        elif choice == "6":
            print("Goodbye!")
            break
        
        else:
            print("Invalid choice")
            input("\nPress Enter to go back to Options")


if __name__ == '__main__':
    main()

