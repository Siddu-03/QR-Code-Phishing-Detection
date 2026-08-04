import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { FaCloudUploadAlt } from "react-icons/fa";

import { useScanner } from "../hooks/useScanner";
import Loader from "../components/common/Loader";
import ErrorCard from "../components/common/ErrorCard";

export default function Upload() {
  const [preview, setPreview] = useState("");
  const { loading, error, scan } = useScanner();
  const navigate = useNavigate();

  const handleImage = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setPreview(URL.createObjectURL(file));

    const result = await scan(file);
    if (result) {
      navigate("/results", { state: { result } });
    }
  };

  return (
    <div className="min-h-screen bg-gray-100 py-10">
      <div className="max-w-4xl mx-auto bg-white rounded-3xl shadow-xl p-10">
        <h1 className="text-4xl font-bold mb-8">Upload QR Image</h1>

        <label className="cursor-pointer border-4 border-dashed border-blue-500 rounded-3xl h-72 flex flex-col justify-center items-center hover:bg-blue-50 transition">
          <FaCloudUploadAlt className="text-6xl text-blue-500" />

          <p className="mt-4 text-gray-600">Click to Upload QR Image</p>

          <input
            hidden
            type="file"
            accept="image/*"
            onChange={handleImage}
            disabled={loading}
          />
        </label>

        {preview && (
          <img
            src={preview}
            alt="Upload preview"
            className="mt-8 rounded-xl shadow-lg mx-auto max-h-80"
          />
        )}

        {loading && <Loader />}
        {error && <ErrorCard message={error} />}
      </div>
    </div>
  );
}