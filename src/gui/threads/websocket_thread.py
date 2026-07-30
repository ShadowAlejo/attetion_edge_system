import json
import asyncio
import websockets
from PyQt6.QtCore import QThread, pyqtSlot
import numpy as np
from enum import Enum


class CustomJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Enum):
            return obj.name
        if hasattr(obj, '__dict__'):
            return dict(obj.__dict__)
        return super().default(obj)


class WebsocketThread(QThread):
    def __init__(self, host="0.0.0.0", port=8765, parent=None):
        super().__init__(parent)
        self.host = host
        self.port = port
        self.loop = None
        self.connected_clients = set()

    async def _start_server(self):
        """Inicia el servidor y lo mantiene corriendo."""
        async with websockets.serve(self._handler, self.host, self.port):
            print(f"[WebSocket] Servidor iniciado en ws://{self.host}:{self.port}/ws")
            # Mantener la corrutina viva para siempre
            await asyncio.Future()

    def run(self):
        """Punto de entrada del hilo de PyQt6."""
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        
        # Iniciar el servidor dentro del contexto del loop ya corriendo
        try:
            self.loop.run_until_complete(self._start_server())
        except asyncio.CancelledError:
            pass

    async def _handler(self, websocket): # Removed type hint since websocket depends on websockets version, easier this way
        """Maneja nuevas conexiones."""
        self.connected_clients.add(websocket)
        try:
            # Mantener la conexión viva hasta que el cliente cierre
            async for _ in websocket:
                pass
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            self.connected_clients.remove(websocket)

    def stop(self):
        """Detiene el servidor y el bucle de eventos."""
        if self.loop is not None:
            # Cancelar todas las tareas pendientes para destrabar asyncio.Future()
            for task in asyncio.all_tasks(self.loop):
                self.loop.call_soon_threadsafe(task.cancel)
            self.loop.call_soon_threadsafe(self.loop.stop)

    @pyqtSlot(dict)
    def broadcast_metrics(self, metrics: dict):
        """
        Slot para recibir datos desde MainWindow (ejecutado por el hilo principal o hilo de video)
        y encolar su envío en el bucle de eventos asíncrono.
        """
        if not self.loop or not self.connected_clients:
            return

        json_data = json.dumps(metrics, cls=CustomJSONEncoder)
        
        # Crear una tarea en el bucle asíncrono desde otro hilo
        asyncio.run_coroutine_threadsafe(
            self._broadcast_to_clients(json_data), self.loop
        )

    async def _broadcast_to_clients(self, message: str):
        """Envía el mensaje a todos los clientes conectados de manera concurrente."""
        if not self.connected_clients:
            return
            
        websockets_list = list(self.connected_clients)
        # Crear tareas para enviar a todos los clientes sin bloquear
        tasks = [asyncio.create_task(ws.send(message)) for ws in websockets_list]
        
        # Esperar a que todos los envíos terminen e ignorar errores de conexión cerrada
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for ws, result in zip(websockets_list, results):
            if isinstance(result, websockets.exceptions.ConnectionClosed):
                self.connected_clients.discard(ws)
