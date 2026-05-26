#include <iostream>
#include <queue>
#include <map>

#define InOrder 1
#define PreOrder 2
#define PostOrder 3


template <class T>
class TraversalStrategy
{
public:
    virtual ~TraversalStrategy() = default;
    virtual Node<T>* begin(Node<T>* root) = 0;
    virtual Node<T>* next(Node<T>* current) = 0;
};

template<class T>
class BinaryTree
{
public:
    // Constructors and destructor
    BinaryTree();
    BinaryTree(const BinaryTree& other);
    BinaryTree& operator=(const BinaryTree& other); // cpp only
    ~BinaryTree(); // cpp only

    // Public methods
    void clear();
    void setInOrderTraversal();
    void setPreOrderTraversal();
    void setPostOrderTraversal();
    
    iterator begin();
    iterator end();
    
    void insertNode(T value);
    void deleteNode(T value);
};

int main() 
{
    BinaryTree<int> tree;

    tree.insertNode(1);
    tree.insertNode(2);
    tree.insertNode(3);
    tree.insertNode(4);
    tree.insertNode(5);
    tree.insertNode(6);

    std::cout << "Inorder traversal using iterator: " << std::endl;
    for (auto it = tree.begin(); it != tree.end(); ++it)
        std::cout << *it << " ";
    std::cout << std::endl;

    tree.setPreOrderTraversal();
    std::cout << "Preorder traversal using iterator: " << std::endl;
    for (auto it = tree.begin(); it != tree.end(); ++it)
        std::cout << *it << " ";
    std::cout << std::endl;

    tree.setPostOrderTraversal();
    std::cout << "Postorder traversal using iterator: " << std::endl;
    for (auto it = tree.begin(); it != tree.end(); ++it)
        std::cout << *it << " ";
    std::cout << std::endl;

    tree.deleteNode(3);

    std::cout << "Postorder traversal after removing 3: " << std::endl;
    for (auto it = tree.begin(); it != tree.end(); ++it)
        std::cout << *it << " ";
    std::cout << std::endl;
    
    return 0;
}