#include <iostream>
#include <queue>
#include <map>

#define InOrder 1
#define PreOrder 2
#define PostOrder 3

using namespace std;

template <class T>
struct Node
{
    T data;
    Node* left;
    Node* right;
    Node* parent;

    Node(const T& val = T()) : data(val), left(nullptr), right(nullptr), parent(nullptr) {};
};

template <class T>
class TraversalStrategy
{
public:
    virtual ~TraversalStrategy() {};
    virtual Node<T>* begin(Node<T>* root) = 0;
    virtual Node<T>* next(Node<T>* current) = 0;
};

template <class T>
class InOrderTraversal : public TraversalStrategy<T>
{
public:
    Node<T>* begin(Node<T>* root) override 
    {
        Node<T>* curr = root;
        while (curr && curr->left) curr = curr->left;
        return curr;
    }

    Node<T>* next(Node<T>* current) override
    {
        if (!current) return nullptr;

        if(current->right)
        {
            Node<T>* n = current->right;
            while(n->left) n = n->left;
            return n;
        }

        Node<T>* p = current->parent;
        Node<T>* child = current;

        while(p && p->right == child)
        {
            child = p;
            p = p->parent;
        }

        return p;
    }
};

template <typename T>
class PreOrderTraversal : public TraversalStrategy<T> 
{
public:
    Node<T>* begin(Node<T>* root) override { return root; }
    Node<T>* next(Node<T>* current) override {
        if (!current) return nullptr;
        if (current->left) return current->left;
        if (current->right) return current->right;
        Node<T>* p = current->parent;
        Node<T>* child = current;
        while (p) {
            if (p->left == child && p->right) return p->right;
            child = p;
            p = p->parent;
        }
        return nullptr;
    }
};

// PostOrder Traversal Strategy
template <typename T>
class PostOrderTraversal : public TraversalStrategy<T> {
public:
    Node<T>* begin(Node<T>* root) override {
        Node<T>* curr = root;
        while (curr) {
            if (curr->left) curr = curr->left;
            else if (curr->right) curr = curr->right;
            else break;
        }
        return curr;
    }
    Node<T>* next(Node<T>* current) override {
        if (!current || !current->parent) return nullptr;
        Node<T>* p = current->parent;
        if (p->right && p->right != current) {
            Node<T>* n = p->right;
            while (n) {
                if (n->left) n = n->left;
                else if (n->right) n = n->right;
                else break;
            }
            return n;
        }
        return p;
    }
};

// enum class TraversalType {
//     InOrder,
//     PreOrder,
//     PostOrder
// };

template<class T>
class TraversalFactory {
private:
    TraversalFactory() 
    {
        traversals[InOrder] = new InOrderTraversal<T>;
        traversals[PreOrder] = new PreOrderTraversal<T>;
        traversals[PostOrder] = new PostOrderTraversal<T>;

    };

    static TraversalFactory<T>* TraversalInstance;

    map<int, TraversalStrategy<T>*> traversals; 

public:

    static TraversalFactory<T>* getInstance() 
    {
        if(!TraversalInstance)
            TraversalInstance = new TraversalFactory<T>();

        return TraversalInstance;
    }

    TraversalStrategy<T>* create(int type) {
        TraversalStrategy<T>* traversal = nullptr;

        traversal = traversals[type];

        return traversal;
    }

    

    TraversalFactory(const TraversalFactory&) = delete;
    TraversalFactory& operator=(const TraversalFactory&) = delete;
};

template<class T>
TraversalFactory<T>* TraversalFactory<T>::TraversalInstance = nullptr;


template<class T>
class BinaryTree
{
    Node<T>* root;
    TraversalStrategy<T>* traversalStrategy;


    Node<T>* insertLevelOrder(Node<T>* root, T value)
    {
        if (!root) return new Node<T>(value);

        queue<Node<T>*> q;
        q.push(root);

        while (!q.empty()) 
        {
            Node<T>* curr = q.front(); q.pop();
            if (!curr->left) { 
                curr->left = new Node<T>(value); 
                curr->left->parent = curr;
                break; 
            }
            else q.push(curr->left);
            if (!curr->right) { 
                curr->right = new Node<T>(value); 
                curr->right->parent = curr;
                break; 
            }
            else q.push(curr->right);
        }

        return root;
    }

    Node<T>* findMin(Node<T>* node) 
    {
        while (node && node->left) node = node->left;
        return node;
    }

    Node<T>* deleteRecursive(Node<T>* node, T value) 
    {
        if (!node) return nullptr;
        if (node->data == value) {
            if (!node->left && !node->right) { delete node; return nullptr; }
            if (!node->left) { 
                Node<T>* temp = node->right; 
                if (temp) temp->parent = node->parent;
                delete node; 
                return temp; 
            }
            if (!node->right) { 
                Node<T>* temp = node->left; 
                if (temp) temp->parent = node->parent;
                delete node; 
                return temp; 
            }
            Node<T>* succ = findMin(node->right);
            node->data = succ->data;
            node->right = deleteRecursive(node->right, succ->data);
            if (node->right) node->right->parent = node;
        } else {
            node->left = deleteRecursive(node->left, value);
            if (node->left) node->left->parent = node;
            node->right = deleteRecursive(node->right, value);
            if (node->right) node->right->parent = node;
        }
        return node;
    }

    void clearRecursive(Node<T>* node) 
    {
        if (!node) return;
        clearRecursive(node->left);
        clearRecursive(node->right);
        delete node;
    }

    Node<T>* copyRecursive(Node<T>* node) 
    {
        if (!node) return nullptr;
        Node<T>* newNode = new Node<T>(node->data);
        newNode->left = copyRecursive(node->left);
        if (newNode->left) newNode->left->parent = newNode;
        newNode->right = copyRecursive(node->right);
        if (newNode->right) newNode->right->parent = newNode;
        return newNode;
    }

public:
    class iterator
    {
        Node<T>* current;
        TraversalStrategy<T>* strategy;
    public:
        iterator(Node<T>* node, TraversalStrategy<T>* strat) : current(node), strategy(strat) {};
        
        T& operator*() { return current->data; }
        
        iterator& operator++() 
        { 
            current = strategy->next(current); 
            return *this;
        }
        
        bool operator!=(const iterator& other) const
        {
            return current != other.current;
        }
    };

    BinaryTree& operator=(const BinaryTree& other)
    {
        if (this != &other)
        {
            clear();
            root = copyRecursive(other.root);
        }
        return *this;

    }

    ~BinaryTree() 
    { 
        clear(); 
        delete traversalStrategy;
    }

    void clear() 
    { 
        clearRecursive(root); root = nullptr; 
    }

    void setTraversalStrategy(int type) {
        if (traversalStrategy) delete traversalStrategy;
        traversalStrategy = TraversalFactory<T>::getInstance()->create(type);
    }

    void setInOrderTraversal()    { setTraversalStrategy(InOrder); }
    void setPreOrderTraversal()   { setTraversalStrategy(PreOrder); }
    void setPostOrderTraversal()  { setTraversalStrategy(PostOrder); }

    iterator begin() { return iterator(traversalStrategy->begin(root), traversalStrategy); }
    iterator end() { return iterator(nullptr, traversalStrategy); }

    void insertNode(T value) {
        if (!root) root = new Node<T>(value);
        else insertLevelOrder(root, value);
    }

    void deleteNode(T value) 
    { 
        root = deleteRecursive(root, value); 
    }

    BinaryTree() : root(nullptr), traversalStrategy(NULL) {
        setInOrderTraversal();
    }

    BinaryTree(const BinaryTree& other) : root(nullptr) 
    {
        root = copyRecursive(other.root);
    }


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

    cout<<"Inorder traversal using iterator: "<<endl;
    for (auto it = tree.begin(); it != tree.end(); ++it)
    cout << *it << " ";
    cout << endl;

    tree.setPreOrderTraversal();
    cout<<"Preorder traversal using iterator: "<<endl;
    for (auto it = tree.begin(); it != tree.end(); ++it)
    cout << *it << " ";
    cout << endl;

    tree.setPostOrderTraversal();
    cout<<"Postorder traversal using iterator: "<<endl;
    for (auto it = tree.begin(); it != tree.end(); ++it)
    cout << *it << " ";
    cout << endl;

    tree.deleteNode(3);

    cout<<"Postorder traversal after removing 3: "<<endl;
    for (auto it = tree.begin(); it != tree.end(); ++it)
    cout << *it << " ";
    cout << endl;
    
    return 0;
}