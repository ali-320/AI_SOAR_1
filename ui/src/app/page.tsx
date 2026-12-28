import Dashboard from "@/components/dashboard/Dashboard";
import { MitreCatalogProvider } from "@/components/mitre/MitreContext";

export default function HomePage() {
  return (
    <MitreCatalogProvider>
      <Dashboard />
    </MitreCatalogProvider>
  );
}
