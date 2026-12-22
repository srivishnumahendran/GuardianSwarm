import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { createBrowserRouter, RouterProvider } from 'react-router';
import { NotFound, pages, Shell } from './app';
import './theme.css';

const router = createBrowserRouter([{
  element: <Shell />,
  children: [
    { path: '/', element: <pages.Overview /> }, { path: 'replay', element: <pages.Replay /> }, { path: 'analytics', element: <pages.Analytics /> },
    { path: 'evaluation', element: <pages.Evaluation /> }, { path: 'models', element: <pages.Models /> }, { path: 'lab', element: <pages.Lab /> },
    { path: 'methodology', element: <pages.Methodology /> }, { path: '*', element: <NotFound /> },
  ],
}], { basename: import.meta.env.BASE_URL.replace(/\/$/, '') || '/' });

createRoot(document.getElementById('root')!).render(<StrictMode><RouterProvider router={router} /></StrictMode>);
