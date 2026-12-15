document.getElementById("layers").addEventListener("change",function(){
    userCalculate();
})
document.getElementById("sect").addEventListener("change",function(){
    userCalculate();
})
document.getElementById("width").addEventListener("keyup",function(){
    userCalculate();
})
document.getElementById("width").addEventListener("change",function(){
    userCalculate();
})

document.getElementById("length").addEventListener("keyup",function(){
    userCalculate();
})
document.getElementById("length").addEventListener("change",function(){
    userCalculate();
})
document.getElementById("quantity").addEventListener("keyup",function(){
    userCalculate();
})
document.getElementById("quantity").addEventListener("change",function(){
    userCalculate();
})
document.getElementById("total").addEventListener("change",function(){
    userCalculate();
})

function userCalculate() {
    var xwidth = document.getElementById("width").value;
    var xheight = document.getElementById("length").value;
    var xlayer = document.getElementById("layers").value;
    var xquantity = document.getElementById("quantity").value;
    var result = document.getElementById("total");
    var sect = document.getElementById("sect").value;
    
    if(xwidth>0 && xheight>0 && xquantity>0 && sect.length>0 && (xlayer=='single-layer' || xlayer=='double-layer')) {
        var total;
        if(sect == "private-sector") {
            if(xlayer == "single-layer"){
                total = (xwidth * xheight * 1.5 * xquantity) + 200; 
            }
            else {
                total = (xwidth * xheight * 2.5 * xquantity) + 300; 
            }
            result.value = total + " L.E";
        }
        else if(sect == "student") {
            if(xlayer == "single-layer"){
                total = (xwidth * xheight * 2 * xquantity);
                if(total < 200){total = 200;}
            }
            else {
                total = (xwidth * xheight * 3 * xquantity);
                if(total < 300){total = 300;}
            }
            result.value = total + " L.E";
        }
    }
    else {
        result.value = " ---- ";
    }
}