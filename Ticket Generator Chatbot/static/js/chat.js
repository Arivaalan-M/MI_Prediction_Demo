document.addEventListener('DOMContentLoaded', () => {

    const messageInput = document.getElementById('message-input');
    const sendButton = document.getElementById('send-button');
    const chatMessages = document.getElementById('chat-messages');
    const ticketList = document.getElementById('ticket-list');
    const noTicketsMsg = document.getElementById('no-tickets');
    const refreshTimeSpan = document.getElementById('refresh-time');
    
    const miButton = document.getElementById('mi-process-button');  // MI Button
    const injectButton = document.getElementById('inject-button');  // INJECT Button

    // Initial fetch
    fetchTickets();

    // Auto-refresh tickets every 30 seconds
    setInterval(fetchTickets, 30000);

    // Send message handlers
    sendButton.addEventListener('click', sendMessage);

    messageInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    // MI Button Handler
    if (miButton) {
        miButton.addEventListener('click', processMI);
    }

    // Inject Button Handler
    if (injectButton) {
        injectButton.addEventListener('click', injectTickets);
    }

    function sendMessage() {
        const message = messageInput.value.trim();
        if (!message) return;

        addMessage('user', message);
        messageInput.value = '';

        const bubbling = addBubbling();

        fetch('/send_message', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message })
        })
        .then(response => response.json())
        .then(data => {
            bubbling.remove();
            addMessage('bot', data.reply);
            fetchTickets();
        })
        .catch(error => {
            console.error('Error:', error);
            bubbling.remove();
            addMessage('bot', '❌ Sorry, something went wrong.');
        });
    }

    // ----------------------------
    // Inject Tickets (CSV)
    // ----------------------------
    function injectTickets() {
        if (!injectButton) return;

        injectButton.disabled = true;

        addMessage('user', 'Adding monitor tickets');

        const bubbling = addBubbling();

        fetch('/inject_tickets', {
            method: 'POST'
        })
        .then(response => response.json())
        .then(data => {
            bubbling.remove();
            addMessage('bot', data.message);
            fetchTickets();
            injectButton.disabled = false;
        })
        .catch(error => {
            console.error('Inject Error:', error);
            bubbling.remove();
            addMessage('bot', '❌ Error injecting tickets.');
            injectButton.disabled = false;
        });
    }

    // ----------------------------
    // Major Incident Processing
    // ----------------------------
    function processMI() {
        if (!miButton) return;

        miButton.disabled = true;

        addMessage('user', '⚙️ Process Major Incidents');

        const bubbling = addBubbling();

        fetch('/process_mi', {
            method: 'POST'
        })
        .then(response => response.json())
        .then(data => {
            bubbling.remove();
            addMessage('bot', data.message);
            fetchTickets();
            miButton.disabled = false;
        })
        .catch(error => {
            console.error('MI Processing Error:', error);
            bubbling.remove();
            addMessage('bot', '❌ Error processing Major Incidents.');
            miButton.disabled = false;
        });
    }

    // ----------------------------
    // Fetch Tickets
    // ----------------------------
    function fetchTickets() {
        if (!ticketList || !noTicketsMsg) return;

        fetch('/get_tickets')
        .then(response => response.json())
        .then(data => {

            ticketList.innerHTML = '';
            const tickets = data.tickets || [];

            if (tickets.length === 0) {
                noTicketsMsg.style.display = 'block';
            } else {
                noTicketsMsg.style.display = 'none';

                tickets.forEach(ticket => {
                    const li = document.createElement('li');

                    const createdDate = formatDate(
                        ticket.sys_created_on || ticket.created
                    );

                    li.innerHTML = `
                        <div class="ticket-number">${ticket.number}</div>
                        <div class="ticket-desc">${ticket.short_description}</div>
                        <div class="ticket-date">${createdDate}</div>
                    `;

                    ticketList.appendChild(li);
                });
            }

            if (refreshTimeSpan) {
                refreshTimeSpan.textContent = getCurrentTime();
            }

        })
        .catch(error => {
            console.error('Error fetching tickets:', error);

            if (noTicketsMsg) {
                noTicketsMsg.textContent = 'Error loading tickets.';
                noTicketsMsg.style.display = 'block';
            }
        });
    }

    function formatDate(dateStr) {
        if (!dateStr) return '';

        const date = new Date(dateStr);
        const now = new Date();
        const diffMs = now - date;
        const diffMins = Math.floor(diffMs / 60000);

        if (diffMins < 60) return `${diffMins}m ago`;

        const diffHours = Math.floor(diffMins / 60);
        if (diffHours < 24) return `${diffHours}h ago`;

        return date.toLocaleDateString();
    }

    // ----------------------------
    // Chat UI Helpers
    // ----------------------------
    function addMessage(sender, text) {
        const messageDiv = document.createElement('div');
        messageDiv.classList.add('message', sender);

        messageDiv.innerHTML = `
            <p>${text}</p>
            <span class="timestamp">${getCurrentTime()}</span>
        `;

        chatMessages.appendChild(messageDiv);
        scrollToBottom();
    }

    function addBubbling() {
        const bubblingDiv = document.createElement('div');
        bubblingDiv.classList.add('bubbling', 'bot');

        bubblingDiv.innerHTML = `
            <div class="dot"></div>
            <div class="dot"></div>
            <div class="dot"></div>
        `;

        chatMessages.appendChild(bubblingDiv);
        scrollToBottom();

        return bubblingDiv;
    }

    function getCurrentTime() {
        const now = new Date();
        return now.toLocaleTimeString([], {
            hour: '2-digit',
            minute: '2-digit'
        });
    }

    function scrollToBottom() {
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

});