const menuItem = document.getElementById('menuItem').value.trim();
const styleSheet = document.styleSheets[0]; // Assuming you want to add to the first stylesheet
styleSheet.insertRule(`#btn${menuItem} { background-color: #b02a37 !important; border-color: #b02a37 !important;}`, styleSheet.cssRules.length);