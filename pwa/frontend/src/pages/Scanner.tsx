import { useNavigate } from "react-router-dom";

import CameraScanner from "../components/scanner/CameraScanner";
import Loader from "../components/common/Loader";
import ErrorCard from "../components/common/ErrorCard";
import { useScanner } from "../hooks/useScanner";

export default function Scanner() {
  const { loading, error, scan } = useScanner();
  const navigate = useNavigate();

  const handleCapture = async (file: File) => {
    // useScanner's own `loading` flag already guards re-entrancy on the
    // hook side, but we also pass it down as `paused` so CameraScanner
    // stops firing new captures while one is in flight.
    const result = await scan(file);
    if (result) {
      navigate("/results", { state: { result } });
    }
  };

  return (
    <div className="min-h-screen bg-gray-100 py-10 px-6">
      <div className="max-w-5xl mx-auto">
        <h1 className="text-4xl font-bold text-center mb-3">
          QR Code Scanner
        </h1>

        <p className="text-center text-gray-500 mb-10">
          Point your camera at a QR code to check if it is safe.
        </p>

        <div className="bg-white rounded-3xl shadow-xl p-8">
          <div className="border-4 border-dashed border-blue-500 rounded-3xl p-5">
            <CameraScanner onCapture={handleCapture} paused={loading} />
          </div>

          {loading && <Loader />}
          {error && <ErrorCard message={error} />}
        </div>
      </div>
    </div>
  );
}