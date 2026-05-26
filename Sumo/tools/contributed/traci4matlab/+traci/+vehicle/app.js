import React from "react";

const products = [
  {
    name: "Puma Shoes",
    price: "$40",
    image: "https://via.placeholder.com/150x100?text=Puma+Shoes", // Replace with actual image URL
    buttonColor: "bg-red-600",
  },
  {
    name: "Smart watch",
    price: "$120",
    image: "https://via.placeholder.com/150x100?text=Smart+Watch", // Replace with actual image URL
    buttonColor: "bg-teal-700",
  },
  {
    name: "Top for Women",
    price: "$20",
    image: "https://via.placeholder.com/150x100?text=Top+for+Women", // Replace with actual image URL
    buttonColor: "bg-blue-800",
  },
];

function ProductCard({ product }) {
  return (
    <div className="bg-white rounded-md shadow-md p-4 w-64 text-center">
      <img src={product.image} alt={product.name} className="mx-auto mb-4" />
      <h2 className="text-lg font-semibold">{product.name}</h2>
      <p className="text-gray-400 text-sm">
        Garnier Pure Active Miceller cleansing water. 125 ml
      </p>
      <p className="text-lg font-bold my-2">{product.price}</p>
      <button className={`${product.buttonColor} text-white py-2 w-full rounded-md`}>
        ADD TO CART
      </button>
    </div>
  );
}


function App() {
  return (
    <div className="min-h-screen bg-blue-100 flex items-center justify-center space-x-6">
      {products.map((product, index) => (
        <ProductCard key={index} product={product} />
      ))}
    </div>
  );
}

export default App;